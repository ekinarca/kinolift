#!/usr/bin/env python3
"""Tests for tools/check-build-paths.py: what it finds, what it lets pass, and what it reports.

    python3 -I tools/tests/test_check_build_paths.py

Each test runs the script on files written into its own folder under one fresh mktemp folder,
with an environment that names only the folders the test chooses (and a rustc that does not
exist, so the real toolchain's sysroot plays no part). That folder is printed and left in place
for inspection; nothing is ever deleted. Needs Python 3.9 or newer and nothing else.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "check-build-paths.py"
WORK = Path(tempfile.mkdtemp(prefix="kinolift-check-build-paths-test.")).resolve()


class CheckBuildPaths(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = WORK / self._testMethodName
        self.dir.mkdir()
        self.stage = self.dir / "stage"
        self.stage.mkdir()
        # A home folder that is neither /Users/NAME nor /home/NAME, so that only its being HOME
        # can make it count.
        self.home = self.dir / "srv" / "al"
        self.home.mkdir(parents=True)
        self.env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(self.home),
            "RUSTC": str(self.dir / "no-such-rustc"),
            "TMPDIR": "/tmp",
        }
        if os.name == "nt":
            self.env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "")

    def write(self, name: str, data: bytes) -> Path:
        path = self.stage / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def run_check(self, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
        full_env = dict(self.env)
        full_env.update(env or {})
        return subprocess.run(
            [sys.executable, "-I", str(SCRIPT), "--workspace", str(self.dir / "ws"), *args],
            capture_output=True,
            text=True,
            env=full_env,
            timeout=120,
        )

    def assert_passes(self, *args: str, env: dict[str, str] | None = None) -> None:
        r = self.run_check(*args, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("ok:", r.stderr)

    def assert_finds(self, *args: str, env: dict[str, str] | None = None, says: list[str]) -> str:
        r = self.run_check(*args, env=env)
        self.assertEqual(r.returncode, 1, r.stderr)
        for text in says:
            self.assertIn(text, r.stderr)
        return r.stderr

    def test_a_remapped_program_passes(self) -> None:
        program = self.write(
            "kinolift",
            b"\x00\x01crates/kinolift-cli/src/main.rs"
            b"/cargo/registry/src/index.crates.io-1949cf8c6b5b557f/clap-4.6.10/src/lib.rs"
            b"/rustc/ac68faa20c58cbccd01ee7208bf3b6e93a7d7f96/library/core/src/fmt/mod.rs\x00"
            b"/opt/homebrew/lib/libvulkan.1.dylib\x00/tmp/kinolift.sock\x00"
            b"/Users/Shared/x/\x00/home/<user>/x/\x00/home/$USER/x/\x00C:\\Users\\Public\\x\\\x00",
        )
        self.assert_passes("--executable", str(program), str(self.stage))

    def test_cargo_home_is_found_in_any_file(self) -> None:
        self.write("LICENSES/rust-crates.txt", b"see " + str(self.home).encode() + b"/.cargo/registry/src/x/LICENSE\n")
        self.assert_finds(
            str(self.stage),
            says=["LICENSES/rust-crates.txt", "CARGO_HOME (", "/.cargo/registry/src/x/LICENSE"],
        )

    def test_a_folder_counts_only_as_a_whole_name(self) -> None:
        other = str(self.home).encode()
        self.write("a.txt", other + b"ice/x\x00" + other + b".old/x\x00" + other + b"2/x\x00")
        self.assert_passes(str(self.stage))
        self.write("b.txt", other + b"/x\x00")
        self.assert_finds(str(self.stage), says=["b.txt", "HOME ("])

    def test_anyones_home_folder_counts_in_programs_only(self) -> None:
        data = b"\x00/home/runner/work/kinolift/kinolift/src/a.rs\x00"
        self.write("LICENSES/notice.txt", data)
        self.assert_passes(str(self.stage))
        program = self.write("kinolift", data)
        self.assert_finds(
            "--executable",
            str(program),
            str(self.stage),
            says=["someone's home folder", "/home/runner/work/kinolift/kinolift/src/a.rs"],
        )

    @unittest.skipIf(os.name == "nt", "a Unix folder")
    def test_case_and_the_kind_of_slash_do_not_matter(self) -> None:
        data = self.write("a.bin", b"\x00/DATA/builds\\X\\y.rs\x00")
        self.assert_finds("--path", "/data/Builds/x", str(data), says=["/DATA/builds\\X\\y.rs"])

    @unittest.skipUnless(os.name == "nt", "a Windows folder")
    def test_a_windows_folder_matches_in_any_case_and_with_either_slash(self) -> None:
        data = self.write("a.bin", b"\x00d:/A/Kinolift/kinolift\\crates\\x.rs\x00")
        self.assert_finds("--path", "D:\\a\\kinolift\\kinolift", str(data), says=["d:/A/Kinolift/kinolift\\crates\\x.rs"])

    def test_users_folders_on_windows_count_in_programs(self) -> None:
        program = self.write("kinolift.exe", b"\x00C:\\Users\\runneradmin\\.cargo\\registry\\src\\a.rs\x00")
        self.assert_finds("--executable", str(program), says=["someone's home folder", "runneradmin"])

    def test_utf16_text_is_searched(self) -> None:
        text = "C:\\Users\\Runner Admin\\.cargo\\registry\\src\\a.rs".encode("utf-16-le")
        program = self.write("kinolift.exe", b"\x00\x00" + text + b"\x00\x00")
        self.assert_finds("--executable", str(program), says=["someone's home folder", "Runner Admin"])
        self.write("utf16.txt", (str(self.home) + "/x").encode("utf-16-le"))
        self.assert_finds(str(self.stage / "utf16.txt"), says=["HOME ("])

    def test_the_system_temporary_folder_does_not_count(self) -> None:
        self.write("a.txt", b"/tmp/x\x00/var/tmp/y\x00")
        self.assert_passes(str(self.stage), env={"TMPDIR": "/tmp/", "TEMP": "/var/tmp"})

    def test_a_private_temporary_folder_does(self) -> None:
        temp = self.dir / "T"
        temp.mkdir()
        self.write("BUILDINFO.txt", b"ncnn=" + str(temp).encode() + b"/ncnn-build\n")
        self.assert_finds(str(self.stage), env={"TMPDIR": str(temp) + "/"}, says=["TMPDIR ("])

    def test_the_workspace_and_extra_folders(self) -> None:
        self.write("a.txt", str(self.dir / "ws").encode() + b"/crates/a.rs\x00")
        self.assert_finds(str(self.stage), says=["the workspace ("])
        self.write("a.txt", b"/data/builds/x/y\x00")
        self.assert_finds("--path", "/data/builds/x", str(self.stage), says=["--path (/data/builds/x)"])

    @unittest.skipIf(os.name == "nt", "symbolic links need privileges on Windows")
    def test_a_folder_reached_through_a_link_is_found_in_both_forms(self) -> None:
        real = self.dir / "real-target"
        real.mkdir()
        link = self.dir / "linked-target"
        link.symlink_to(real)
        self.write("a.txt", str(real).encode() + b"/release/build/x.rs\x00")
        self.assert_finds(str(self.stage), env={"CARGO_TARGET_DIR": str(link)}, says=["CARGO_TARGET_DIR ("])

    def test_every_place_is_listed_once_with_a_count(self) -> None:
        line = str(self.home).encode() + b"/.cargo/registry/src/a.rs"
        program = self.write("kinolift", b"\x00" + line + b"\x00" + line + b"\x00" + str(self.home).encode() + b"/b.rs\x00")
        stderr = self.assert_finds("--executable", str(program), says=["in 3 places", "(2 times)"])
        self.assertEqual(stderr.count("/.cargo/registry/src/a.rs"), 1, stderr)

    def test_a_place_is_named_by_the_most_specific_folder(self) -> None:
        program = self.write("kinolift", b"\x00/home/runner/.cargo/registry/src/a.rs\x00")
        stderr = self.assert_finds(
            "--executable",
            str(program),
            env={"HOME": "/home/runner", "CARGO_HOME": "/home/runner/.cargo"},
            says=["CARGO_HOME (/home/runner/.cargo)", "in 1 places"],
        )
        self.assertNotIn("HOME (/home/runner)", stderr)
        self.assertNotIn("someone's home folder", stderr)

    def test_nothing_to_search_or_a_missing_file_is_an_error(self) -> None:
        self.assertEqual(self.run_check().returncode, 2)
        self.assertEqual(self.run_check(str(self.dir / "missing")).returncode, 2)


if __name__ == "__main__":
    print(f"work directory (kept): {WORK}", file=sys.stderr)
    unittest.main(verbosity=2)
