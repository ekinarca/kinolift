#!/usr/bin/env python3
"""Write the licence notices of the third-party Rust crates compiled into the kinolift binary.

    python3 tools/third-party-licenses.py --target aarch64-apple-darwin --output rust-crates.txt
    python3 tools/third-party-licenses.py --target x86_64-pc-windows-msvc --offline

The crate set is exactly what Cargo.lock resolves for the `kinolift-cli` package on that target:
`cargo metadata --filter-platform <target>`, following normal dependencies only. Build and dev
dependencies are not part of the binary and are left out; proc-macro crates are listed (marked)
because they generate code that is. Workspace crates are Kinolift's own and are covered by
LICENSE-APACHE / LICENSE-AGPL, so they are not repeated here.

For every crate the notice gives the licence expression from its Cargo.toml and reproduces every
licence file its crates.io package ships (LICENSE*, LICENCE*, COPYING*, COPYRIGHT*, NOTICE*,
UNLICENSE*, files under LICENSES/, and the manifest's license-file). Identical texts are printed
once and referenced afterwards. Crates that ship no licence file are flagged, and the standard
text of their licence is appended.

Standard library only (Python 3.9+), so it runs anywhere the package scripts run. CI's cargo-deny
job enforces which licences are acceptable; this script only documents them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT_PACKAGE = "kinolift-cli"
LICENSE_PREFIXES = ("license", "licence", "copying", "copyright", "notice", "unlicense")

MIT_TEMPLATE = """Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

ISC_TEMPLATE = """Permission to use, copy, modify, and/or distribute this software for any
purpose with or without fee is hereby granted, provided that the above
copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
"""

RULE = "-" * 100


def fail(message: str) -> None:
    print(f"[third-party-licenses] error: {message}", file=sys.stderr)
    sys.exit(1)


def cargo_metadata(manifest: Path, target: str, offline: bool) -> dict:
    cargo = os.environ.get("CARGO", "cargo")
    cmd = [
        cargo,
        "metadata",
        "--format-version",
        "1",
        "--locked",
        "--filter-platform",
        target,
        "--manifest-path",
        str(manifest),
    ]
    if offline:
        cmd.append("--offline")
    try:
        out = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError:
        fail(f"{cargo} not found")
    except subprocess.CalledProcessError as e:
        sys.stderr.write(e.stderr.decode("utf-8", "replace"))
        fail(f"{' '.join(cmd)} failed")
    return json.loads(out.stdout)


def normal_closure(meta: dict, root_name: str) -> tuple[dict, list]:
    packages = {p["id"]: p for p in meta["packages"]}
    members = set(meta["workspace_members"])
    roots = [i for i in members if packages[i]["name"] == root_name]
    if len(roots) != 1:
        fail(f"workspace package {root_name!r} not found")
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    seen = set()
    stack = [roots[0]]
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        for dep in nodes[pid]["deps"]:
            if any(k.get("kind") is None for k in dep["dep_kinds"]):
                stack.append(dep["pkg"])
    third_party = sorted(
        (packages[i] for i in seen if i not in members),
        key=lambda p: (p["name"].lower(), p["version"]),
    )
    return packages, third_party


def licence_files(pkg: dict) -> list[Path]:
    root = Path(pkg["manifest_path"]).parent
    found = []
    try:
        entries = sorted(root.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        entries = []
    for entry in entries:
        name = entry.name.lower()
        if entry.is_file() and name.startswith(LICENSE_PREFIXES):
            found.append(entry)
        elif entry.is_dir() and name in ("licenses", "licences"):
            found.extend(sorted((p for p in entry.rglob("*") if p.is_file()), key=lambda p: str(p).lower()))
    declared = pkg.get("license_file")
    if declared:
        path = (root / declared).resolve()
        if path.is_file() and path not in [f.resolve() for f in found]:
            found.append(path)
    return found


def read_text(path: Path) -> str:
    text = path.read_bytes().decode("utf-8", "replace").replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    while lines and not lines[0]:
        lines.pop(0)
    return "\n".join(lines) + "\n"


def is_proc_macro(pkg: dict) -> bool:
    return any("proc-macro" in t.get("kind", []) for t in pkg.get("targets", []))


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--target", required=True, help="Rust target triple the binary is built for")
    ap.add_argument("--output", type=Path, help="file to write (default: stdout)")
    ap.add_argument("--manifest-path", type=Path, default=repo_root / "Cargo.toml")
    ap.add_argument("--metadata", type=Path, help="read `cargo metadata` JSON from this file instead")
    ap.add_argument("--offline", action="store_true", help="pass --offline to cargo metadata")
    args = ap.parse_args()

    if args.metadata:
        meta = json.loads(args.metadata.read_text(encoding="utf-8"))
    else:
        meta = cargo_metadata(args.manifest_path, args.target, args.offline)
    packages, crates = normal_closure(meta, ROOT_PACKAGE)
    root_version = next(
        packages[i]["version"] for i in meta["workspace_members"] if packages[i]["name"] == ROOT_PACKAGE
    )

    out = []
    w = out.append
    w(f"Third-party Rust crates in kinolift {root_version} ({args.target})")
    w("=" * 100)
    w("")
    w("The kinolift program is built from Kinolift's own crates (Apache-2.0; the kinolift-cli")
    w("application crate is AGPL-3.0-only, see LICENSE-AGPL and LICENSE-APACHE) and the open-source")
    w("Rust crates below, compiled in statically. Each crate is listed with the licence its")
    w("Cargo.toml declares. Where a crate offers a choice (for example \"MIT OR Apache-2.0\"), it is")
    w("used under any of the offered licences; every licence file the crate ships is reproduced.")
    w("Crates marked (proc-macro) run only at compile time and generate code that is part of the")
    w("binary.")
    w("")
    w("Generated by tools/third-party-licenses.py from Cargo.lock (cargo metadata --filter-platform")
    w(f"{args.target}; normal dependencies of {ROOT_PACKAGE}).")
    w("")
    width = max((len(f"{p['name']} {p['version']}") for p in crates), default=10)
    w(f"Crates ({len(crates)}):")
    for p in crates:
        mark = " (proc-macro)" if is_proc_macro(p) else ""
        w(f"  {(p['name'] + ' ' + p['version']).ljust(width)}  {p.get('license') or 'UNDECLARED'}{mark}")
    w("")

    printed: dict[str, str] = {}
    missing_files: list[dict] = []
    for p in crates:
        w(RULE)
        w(f"{p['name']} {p['version']}" + (" (proc-macro)" if is_proc_macro(p) else ""))
        w(f"License: {p.get('license') or 'not declared'}")
        if p.get("source", "") and "crates.io-index" in p.get("source", ""):
            w(f"Source: https://crates.io/crates/{p['name']}/{p['version']}")
        if p.get("repository"):
            w(f"Repository: {p['repository']}")
        if p.get("authors"):
            w(f"Authors: {', '.join(p['authors'])}")
        files = licence_files(p)
        if not files:
            missing_files.append(p)
            w("")
            w("This crate's package ships no licence file; the standard text of its declared licence")
            w("is reproduced at the end of this document, with the authors above as copyright holders.")
        root = Path(p["manifest_path"]).parent
        for f in files:
            text = read_text(f)
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            try:
                rel = f.relative_to(root).as_posix()
            except ValueError:
                rel = f.name
            w("")
            if digest in printed:
                w(f"{rel}: identical to the text printed above for {printed[digest]}.")
            else:
                printed[digest] = f"{p['name']} {p['version']} ({rel})"
                w(f"{rel}:")
                w("")
                out.append(text.rstrip("\n"))
        w("")

    if missing_files:
        w(RULE)
        w("Standard licence texts for crates whose packages ship no licence file")
        w("")
        ids = set()
        for p in missing_files:
            expr = (p.get("license") or "").replace("(", " ").replace(")", " ").replace("/", " OR ")
            ids.update(t for t in expr.split() if t not in ("OR", "AND", "WITH"))
        for spdx in sorted(ids):
            w(f"{spdx}:")
            w("")
            if spdx == "MIT":
                w("Copyright (c) the authors listed for the crate above.")
                w("")
                out.append(MIT_TEMPLATE.rstrip("\n"))
            elif spdx == "ISC":
                w("Copyright (c) the authors listed for the crate above.")
                w("")
                out.append(ISC_TEMPLATE.rstrip("\n"))
            elif spdx == "Apache-2.0":
                w("The text is identical to LICENSE-APACHE shipped with Kinolift.")
            else:
                w(f"See https://spdx.org/licenses/{spdx}.html")
            w("")
        names = ", ".join(f"{p['name']} {p['version']}" for p in missing_files)
        print(f"[third-party-licenses] note: no licence file shipped by: {names}", file=sys.stderr)

    text = "\n".join(out).rstrip("\n") + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        print(f"[third-party-licenses] {len(crates)} crates -> {args.output}", file=sys.stderr)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
