#!/usr/bin/env python3
"""Fail when what goes into a release archive names folders of the machine that built it.

    python3 tools/check-build-paths.py [--workspace DIR] [--path DIR]... [--executable FILE]...
                                       [FILE_OR_DIR]...

tools/package.sh and tools/package.ps1 run this on the staged archive before they write it.

Every file given (folders are searched through) is searched for the folders of this machine: the
workspace (--workspace, default: the repository this script belongs to), the home folder (HOME,
USERPROFILE), CARGO_HOME, RUSTUP_HOME, the Rust sysroot (rustc --print sysroot), CARGO_TARGET_DIR,
the temporary folders (TMPDIR, TEMP, TMP, RUNNER_TEMP), GITHUB_WORKSPACE and each --path, as given
and with links resolved.

A program compiled on this machine (--executable) is also searched for anyone's home folder:
/Users/<name>/, /home/<name>/ and <drive>:\\Users\\<name>\\. The shared ones (Shared, Public,
Default, All Users) and placeholders such as <user> or $USER do not count. Other files are not
searched for those: files made elsewhere (MoltenVK, the Visual C++ runtime, licence texts) may name
folders of the machines that made them, which nothing done here can change.

Text is matched as UTF-8 and as UTF-16LE, ignoring the case of ASCII letters and treating / and \\
alike, and a folder matches only as a whole name: /home/al does not match /home/alice. The
system's own temporary folders (/tmp, /var/tmp, C:\\Windows\\Temp) are not searched for: they name
no user.

Exit status: 0 when nothing is found; 1 when something is, after listing every place found; 2 on a
bad argument or a file that cannot be read.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

# Lower-case ASCII letters and turn \ into /: the same for UTF-8 and UTF-16LE text.
_FOLD_BYTES = bytes.maketrans(b"ABCDEFGHIJKLMNOPQRSTUVWXYZ\\", b"abcdefghijklmnopqrstuvwxyz/")
_FOLD_TEXT = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ\\", "abcdefghijklmnopqrstuvwxyz/")
# ASCII bytes that continue a file or folder name (folded). Bytes above 0x7F do too.
_NAME_BYTES = frozenset(b"abcdefghijklmnopqrstuvwxyz0123456789._-")
# Folders every user shares (folded): never searched for.
_SYSTEM_TEMP = frozenset(["/tmp", "/var/tmp", "/private/tmp", "/private/var/tmp", "/usr/tmp", "/dev/shm"])
_WINDOWS_TEMP = re.compile(r"[a-z]:/(windows/temp|temp|tmp)")
# Home folders that belong to no one, and the first characters of placeholders.
_SHARED_HOMES = frozenset(["shared", "public", "default", "default user", "all users"])
_PLACEHOLDER_START = "<$%{"
# Anyone's home folder in folded text: /users/<name>/ or /home/<name>/ (with a drive letter in
# front of /users/ for Windows).
_HOME_UTF8 = re.compile(rb"/(?:users|home)/([^/\x00-\x1f\"<>|*?]{1,64})/")
_HOME_UTF16 = re.compile(
    rb"/\x00(?:u\x00s\x00e\x00r\x00s\x00|h\x00o\x00m\x00e\x00)/\x00((?:[^/\x00-\x1f\"<>|*?]\x00){1,64})/\x00"
)
_MAX_LISTED = 200


def fold(text: str) -> str:
    """Text in the form it is compared in: lower-case ASCII letters, / for \\."""
    return text.translate(_FOLD_TEXT)


def searched_for(value: str) -> str | None:
    """The folded form of a folder to search for, or None for one that names no user."""
    folded = fold(value).rstrip("/")
    if not folded or folded in _SYSTEM_TEMP or _WINDOWS_TEMP.fullmatch(folded):
        return None
    if re.fullmatch(r"[a-z]:", folded):  # a bare drive would match every path on it
        return None
    return folded


def rust_sysroot() -> str | None:
    """rustc --print sysroot, or None when rustc does not answer."""
    rustc = os.environ.get("RUSTC") or "rustc"
    try:
        out = subprocess.run(
            [rustc, "--print", "sysroot"], capture_output=True, text=True, timeout=120, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def machine_folders(workspace: str, extra: list[str]) -> list[tuple[str, str]]:
    """(what it is and its name, folded name) for every folder of this machine to search for."""
    env = os.environ
    home = env.get("HOME") or env.get("USERPROFILE") or os.path.expanduser("~")
    named = [("the workspace", workspace)]
    named += [("--path", p) for p in extra]
    named += [
        ("HOME", env.get("HOME")),
        ("USERPROFILE", env.get("USERPROFILE")),
        ("CARGO_HOME", env.get("CARGO_HOME") or (os.path.join(home, ".cargo") if home else None)),
        ("RUSTUP_HOME", env.get("RUSTUP_HOME") or (os.path.join(home, ".rustup") if home else None)),
        ("the Rust sysroot", rust_sysroot()),
        ("CARGO_TARGET_DIR", env.get("CARGO_TARGET_DIR")),
        ("TMPDIR", env.get("TMPDIR")),
        ("TEMP", env.get("TEMP")),
        ("TMP", env.get("TMP")),
        ("RUNNER_TEMP", env.get("RUNNER_TEMP")),
        ("GITHUB_WORKSPACE", env.get("GITHUB_WORKSPACE")),
    ]
    seen: dict[str, str] = {}
    for what, value in named:
        if not value:
            continue
        for form in (os.path.abspath(value), os.path.realpath(value)):
            folded = searched_for(form)
            if folded and folded not in seen:
                seen[folded] = f"{what} ({form})"
    return [(what, folded) for folded, what in seen.items()]


def printable_run(data: bytes, start: int, end: int, utf16: bool) -> tuple[int, int]:
    """The bounds of the printable text around data[start:end], as `strings` would show it."""
    step = 2 if utf16 else 1

    def printable(i: int) -> bool:
        if i < 0 or i + step > len(data) or (utf16 and data[i + 1] != 0):
            return False
        return 0x20 <= data[i] <= 0x7E

    left = start
    while start - left < 160 * step and printable(left - step):
        left -= step
    right = end
    while right - end < 240 * step and printable(right):
        right += step
    return left, right


def ends_name(folded: bytes, end: int, utf16: bool) -> bool:
    """Whether a match that stops at `end` takes in a whole name rather than the start of one."""
    if end >= len(folded):
        return True
    if utf16 and end + 1 < len(folded) and folded[end + 1] != 0:
        return False  # a character outside ASCII continues the name
    return folded[end] < 0x80 and folded[end] not in _NAME_BYTES


def scan(path: Path, folders: list[tuple[str, str]], homes: bool) -> dict[str, dict[str, int]]:
    """{what was found: {the text around a place: how many places show that text}}."""
    data = path.read_bytes()
    folded = data.translate(_FOLD_BYTES)
    # One entry per stretch of text: the most specific match in it (the longest folder) names it.
    runs: dict[tuple[int, int, bool], tuple[int, str]] = {}

    def record(start: int, end: int, what: str, utf16: bool, weight: int) -> None:
        key = (*printable_run(data, start, end, utf16), utf16)
        if key not in runs or weight > runs[key][0]:
            runs[key] = (weight, what)

    for what, folder in folders:
        for utf16 in (False, True):
            needle = folder.encode("utf-16-le" if utf16 else "utf-8")
            at = folded.find(needle)
            while at >= 0:
                end = at + len(needle)
                if ends_name(folded, end, utf16):
                    record(at, end, what, utf16, len(needle))
                at = folded.find(needle, at + 1)
    if homes:
        for utf16, pattern in ((False, _HOME_UTF8), (True, _HOME_UTF16)):
            for m in pattern.finditer(folded):
                name = m.group(1).decode("utf-16-le" if utf16 else "utf-8", errors="replace")
                if name in _SHARED_HOMES or name[0] in _PLACEHOLDER_START:
                    continue
                record(m.start(), m.end(), "someone's home folder", utf16, 0)

    found: dict[str, dict[str, int]] = {}
    for (left, right, utf16), (_, what) in runs.items():
        text = data[left:right].decode("utf-16-le" if utf16 else "ascii", errors="replace")
        places = found.setdefault(what, {})
        places[text] = places.get(text, 0) + 1
    return found


def files_under(arg: Path) -> list[Path]:
    """The regular files of `arg`, a file or a folder, in a stable order."""
    if arg.is_dir():
        return sorted(p for p in arg.rglob("*") if p.is_file() and not p.is_symlink())
    return [arg]


def shown_as(f: Path, roots: list[Path]) -> str:
    """How a file is named in the report: relative to the folder it was found in, if any."""
    for root in roots:
        try:
            return str(f.resolve().relative_to(root.resolve()))
        except ValueError:
            continue
    return str(f)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fail when files name folders of the machine that built them.",
        epilog="The top of this script says what is searched for.",
    )
    parser.add_argument(
        "--workspace",
        default=str(Path(__file__).resolve().parent.parent),
        help="the workspace the program was built in (default: this repository)",
    )
    parser.add_argument(
        "--path", action="append", default=[], metavar="DIR", help="another folder of this machine"
    )
    parser.add_argument(
        "--executable",
        action="append",
        default=[],
        metavar="FILE",
        help="a program compiled here: also searched for anyone's home folder",
    )
    parser.add_argument("files", nargs="*", metavar="FILE_OR_DIR", help="files or folders to search")
    args = parser.parse_args()
    if not args.files and not args.executable:
        parser.error("nothing to search: give files, folders or --executable")

    roots = [Path(a) for a in args.files if Path(a).is_dir()]
    work: list[tuple[Path, bool]] = []  # (file, compiled here); programs first
    for name, executable in [*((e, True) for e in args.executable), *((f, False) for f in args.files)]:
        arg = Path(name)
        if not arg.exists():
            print(f"[check-build-paths] error: {arg} does not exist", file=sys.stderr)
            return 2
        work += [(f, executable) for f in files_under(arg)]

    folders = machine_folders(args.workspace, args.path)
    searched: set[Path] = set()
    failed = 0
    listed = 0
    for f, executable in work:
        real = f.resolve()
        if real in searched:
            continue
        searched.add(real)
        try:
            found = scan(f, folders, executable)
        except OSError as e:
            print(f"[check-build-paths] error: cannot read {f}: {e}", file=sys.stderr)
            return 2
        if not found:
            continue
        failed += 1
        total = sum(sum(places.values()) for places in found.values())
        print(
            f"[check-build-paths] {shown_as(f, roots)} names folders of this machine in {total} places:",
            file=sys.stderr,
        )
        for what in sorted(found):
            print(f"  {what}:", file=sys.stderr)
            for text, count in sorted(found[what].items()):
                listed += 1
                if listed > _MAX_LISTED:
                    continue
                times = f"   ({count} times)" if count > 1 else ""
                print(f"    {text}{times}", file=sys.stderr)
    if listed > _MAX_LISTED:
        print(f"[check-build-paths] ... and {listed - _MAX_LISTED} more not listed", file=sys.stderr)
    if failed:
        print(
            f"[check-build-paths] {failed} of {len(searched)} files name folders of this machine",
            file=sys.stderr,
        )
        return 1
    print(
        f"[check-build-paths] ok: {len(searched)} files, none naming a folder of this machine "
        f"({len(folders)} folders searched for)",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
