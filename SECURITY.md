# Security policy

## Reporting a vulnerability

Please report security problems privately, through GitHub's private vulnerability reporting:
open the repository's **Security** tab and choose **Report a vulnerability**
([direct link](https://github.com/ekinarca/kinolift/security/advisories/new)). Do not open a
public issue, pull request or discussion for a vulnerability.

A useful report says:

- what an attacker controls (a video file, a model file, a file planted in a folder, an
  environment variable, a request to the MCP server) and what they gain;
- the Kinolift version (`kinolift --version`), the operating system, and the output of
  `kinolift doctor --json --redact`;
- the steps or a small file that shows the problem, if you have them.

The maintainers will acknowledge the report, keep you informed in the advisory, and credit you
when the fix is published unless you prefer otherwise. Kinolift is maintained by volunteers, so
please allow reasonable time for a fix before you disclose the problem publicly; we will agree on
a date with you in the advisory.

## Supported versions

Security fixes go into the latest release only. Kinolift is at version 0.x: please update to the
newest release before you report, and check that the problem still exists there.

| Version | Supported |
|---|---|
| The latest release (currently 0.1.0) | Yes |
| Anything older | No |

## Scope

Kinolift runs locally, with the permissions of the user who starts it, and makes no network
connections. These are the places where it handles data or code it did not produce itself, and
reports about them are in scope:

- **Video files.** Kinolift reads untrusted video only through FFmpeg (below); its own code parses
  FFmpeg's output (ffprobe's JSON, the NUT frame stream, progress and log lines). A crash, hang or
  memory blow-up in that parsing, or a file that makes Kinolift write somewhere other than the
  output you chose, is in scope.
- **Model files.** ncnn (Tencent, C++, statically linked) parses a model's `.param` and `.bin`
  files; Kinolift reads its own JSON sidecar first. The models in the release archives are pinned
  by SHA-256 in their sidecars and checked before they load. A model you pass with `--model`,
  `--models-dir` or `KINOLIFT_MODELS` is parsed by ncnn, which is not designed to resist malicious
  input: treat a model file like a program and use only models from sources you trust. Problems in
  how Kinolift finds, checks or loads models are in scope; memory-safety bugs in ncnn's parser
  belong upstream as well, and we will help report them.
- **FFmpeg.** FFmpeg is not part of Kinolift: it is a dependency you install, and Kinolift runs
  `ffmpeg` and `ffprobe` as child processes, with arguments passed directly (no shell). It looks for
  them in `--ffmpeg-dir`, then `KINOLIFT_FFMPEG_DIR`, then next to the `kinolift` program, then on the
  `PATH`. Vulnerabilities in FFmpeg itself belong to the [FFmpeg project](https://ffmpeg.org/security.html);
  how Kinolift finds, invokes or trusts FFmpeg is in scope.
- **The Vulkan driver search.** Kinolift loads a Vulkan driver into its own process. On macOS and
  Windows it looks only at absolute paths (next to the program, in the application bundle or prefix,
  the system or SDK folders), never at a bare name that the current directory could satisfy, and
  on macOS it refuses a candidate in a folder every user can write to unless the file belongs to
  root, the current user or the owner of the program. `KINOLIFT_VULKAN_DRIVER` must be an absolute
  path. Any way to make Kinolift load a library planted by someone else is in scope.
- **The MCP server.** `kinolift mcp` speaks the Model Context Protocol over stdio to the client that
  started it, and opens no network port. It runs with the user's permissions and reads and writes
  the files an agent names, with the same rules as the command line: the input is never written and
  an existing output is replaced only on request. Ways for a request to escape those rules, or to
  run code, are in scope.
- **Release archives and the build.** The archives' contents, their checksums and build
  provenance, and the scripts that fetch and verify third-party sources and models
  (`tools/`).

Out of scope: problems that need an attacker who can already run programs as your user or change
the Kinolift installation; denial of service by a video that is simply very large or long; and
findings in third-party software that Kinolift does not make worse.
