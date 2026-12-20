# Product and UX research (as of 2026-12-20)

> Historical research notes from 2026-12-20, kept for the evidence and sources they record. They are not maintained: where they disagree with [the architecture](../ARCHITECTURE.md), that document is authoritative.

Research date: 2026-12-20. All figures below were checked live on that date with the GitHub API, web fetches and forum JSON. Reddit blocks automated access, so **r/VideoEditing, r/editors and r/StableDiffusion could not be scanned directly (UNVERIFIED)**. Their place is taken by the Topaz forum, GitHub issues and HN.

## 1) Topaz Video: current state and why users would leave

**Ownership and lineup**
- Adobe closed its acquisition of Topaz on 2026-09-23. Topaz stays a separate brand ([Adobe blog](https://blog.adobe.com/en/publish/2026/09/23/adobe-completes-acquisition-of-topaz-labs)). TV Tech reports a $340M price; Adobe did not disclose one ([TV Tech](https://www.tvtechnology.com/business/mergers-acquisitions/adobe-completes-purchase-of-topaz-labs)).
- The latest version is Topaz Video 1.8.0, released 2026-12-11 ([release notes](https://community.topazlabs.com/t/topaz-video-1-8-0/106153)). It adds Starlight Precise 2.7 and Starlight Fast 3, both cloud-only ("coming soon for local rendering"). It also adds frame preview, "Independent Grain", a grid/list view, and better error messages. The DMG installer is gone.
- **Models** ([pricing page](https://www.topazlabs.com/pricing), [developer docs](https://developer.topazlabs.com/video-models)):
  - Starlight family: Precise 2.6/2.7, Mini, Sharp, HQ, Fast 2/3.
  - Proteus / Proteus Natural (general), Iris (faces), Rhea/Rhea XL (detail at 4×), Nyx/Nyx XL (denoise), Artemis, Gaia/Gaia 2 (animation/CG), Theia.
  - Interpolation: Apollo, Chronos, Aion. SDR→HDR: Hyperion 2.5/3. Creative upscaling: Astra 2 (cloud only). Plus Stabilization.
- **Workflow features users rely on**:
  - Split slider, side-by-side, and click-and-hold to see the original.
  - Tabs, to compare two presets on the same clip.
  - Presets and an export queue ([docs](https://docs.topazlabs.com/topaz-video/reference-guide/importing-previewing-and-exporting)).
  - After Effects and Resolve plugins.

**Pricing (official page)**
- Topaz Video: $59/mo or $299/yr. Includes 25 cloud credits a month, which expire monthly.
- Video Pro: $699/yr.
- Studio (all apps): $69/mo or $499/yr. Studio Pro: $799/yr.
- Perpetual licences ended in 2025: the switch happened on 2025-09-16, and 2025-10-03 was the last date for late buyers ([CG Channel](https://cgchannel.com/2025/09/topaz-labs-to-end-perpetual-licenses-of-its-software), [forum](https://community.topazlabs.com/t/topaz-studio-transition-questions/95039?page=60)).

**Hardware gaps (official [system requirements](https://docs.topazlabs.com/topaz-video/system-requirements))**
- Not supported at all: Intel Macs, Linux, VMs, eGPUs, Snapdragon.
- Starlight Sharp and HQ do not run locally on Mac or AMD.
- Starlight Mini needs 20 GB VRAM on AMD versus 10 GB on NVIDIA.
- Topaz staff on the forum: "At this time Nvidia cards are more ideal" ([thread](https://community.topazlabs.com/t/nvidia-card-vs-amd-intel-cards/105737)).
- **The opening for Kinolift:** Linux, AMD, Intel Arc and Intel Macs.

**Verified complaints (Topaz forum, 2026)**
- **Finished output deleted:** after a 12-hour Starlight render, the finished video was deleted because an Opus audio track was incompatible with a ProRes MOV container ([thread](https://community.topazlabs.com/t/topaz-video-1-7-2-do-not-delete-video-after-an-error/105801)).
- **Useless errors:** messages amount to "Recoverable Error, Retry", with no automatic retry. Users find a stalled job 10 hours later ([thread](https://community.topazlabs.com/t/recoverable-errors/101597)).
- **No automation:** Starlight cannot run from the command line, and the queue has no pause/resume that survives closing the app ([thread](https://community.topazlabs.com/t/bulk-batch-processing-pain-points-need-cli-starlight-queue-management/99912)).
- **Upgrade nag:** an advert window blocked a perpetual-licence user's production work ([thread](https://community.topazlabs.com/t/a-window-containing-an-advertisement-is-blocking-usage/103090)).
- **Over-processed results:** users call the Rhea XL / Nyx XL look "plastic" and say it hallucinates ([thread](https://community.topazlabs.com/t/has-topaz-video-models-have-improved-over-last-2-years/105990)).
- **Top feature requests**, from the forum's top-ideas list:
  - Local Starlight Mini on Personal plans
  - Pause, plus "shut down when the queue finishes" and "stop macOS sleeping"
  - Timecode passthrough
  - A legal/full colour-range flag
  - Dust and scratch removal
  - Manual or offline model installs

**What would make them switch:** all of these together, not just one.
- Free, with no account.
- Starlight-class temporal quality running locally. SeedVR2 has become the community's reference here; ComfyUI has supported it natively since v0.28.0 ([numz README](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler)). Video2X issue [#1535](https://github.com/k4yt3x/video2x/issues/1535) sums up the gap: "comfyui is too complex."
- Support for the platforms Topaz drops.
- Crash-proof, resumable jobs.
- A CLI.

## 2) Lessons from Upscayl and video2x

**Upscayl** ([repo](https://github.com/upscayl/upscayl)): 54,589★, AGPL-3.0.
- Last release v2.15.0 on 2024-12-25; last commit 2026-03-27. The users' "Will there be new versions?" issue (#1446) drew complaints about the stale bot.
- **Why it won:**
  - It does one job: drop an image, pick a model, upscale.
  - It ships everywhere: Flathub, Snap, AUR, AppImage, Mac App Store, brew.
  - A single ncnn-Vulkan binary, no Python.
  - Free, and it reached the HN front page twice (296 and 318 points) ([2022](https://news.ycombinator.com/item?id=32628761), [2024](https://news.ycombinator.com/item?id=39887931)).
- **Video demand:**
  - Issue [#666](https://github.com/upscayl/upscayl/issues/666) "Gif and Video" has been open since 2024 (+9 reactions, 24 comments).
  - A maintainer wrote they are "definitely not bundling Python dependency hell."
  - Upscayl Cloud is an image-only beta ([upscayl.org/cloud](https://upscayl.org/cloud)).
  - **Implication:** Kinolift's uv-managed Python must be invisible and repairable. Ship a fast path that needs no Python, so the first result does not depend on it.
- **Where its support load comes from** (most-commented issues):
  - Memory failures on large images (#493, 55 comments)
  - "Does not upscale" (#229)
  - Paths with UTF-8 characters (#770)
  - Windows on ARM (#834)
  - "INVALID GPU OR FAILED" (#326)
  - AMD context loss on radv (#1414, 2026)
  - The README itself warns "Many iGPUs do not work"
- **Locales:** 20, including zh, ja, tr, pt-br, de and es, but **no Korean**.

**video2x** ([repo](https://github.com/k4yt3x/video2x)): 23,176★, AGPL-3.0.
- Last release 6.4.0 on 2025-01-24; 157 open issues.
- Issue counts by keyword (they overlap): ffmpeg 410, GPU 373, Vulkan 350, crash 76.
- **Main failure types:**
  - Black output (#1452, #1398)
  - Audio/video desync (#1360)
  - Broken timestamps (non-monotonic PTS) on AVI input (#1521)
  - Hardware encoders failing (AMF #1342, Intel #1478)
  - 22 GB of system RAM use (#1515)
  - RIFE flicker (#1499)
  - Docker not seeing the GPU (#1205)
  - Requests for native macOS (#1535)
- **Recent issues are mostly unfilled templates** (#1534, #1537, #1538, #1542, #1543, #1546). Lesson: put a one-click, pre-filled diagnostics report in the app.

**New direct competitor: LocalSR** ([HerRei/local-upscale](https://github.com/HerRei/local-upscale)), 536★, created 2026-08.
- Same stack as Kinolift's: Tauri, AGPL.
- Checks the GPU on first start (CUDA, DirectML, ROCm). Has a slider compare, hold-M to see the original, recipes and a queue.
- Video is upscaled frame by frame, and its README admits this can flicker. **Kinolift's edge:** temporal diffusion plus scene chunking.
- Separate warning: several repos created around 2026-12-10/15 with Topaz names and 220–380★ (e.g. [xuem1ller/topaz-video-enhance-ai-4](https://github.com/xuem1ller/topaz-video-enhance-ai-4)) look like malware lures (an inference, not confirmed). Sign the binaries, reserve the package names early, and publish one list of official download channels.

## 3) Ideal first-run flow

1. **Privacy first.** Nothing touches the network until setup is done (LocalSR's approach), with explicit toggles for update checks and crash reports. Language is auto-detected; theme follows the system.
2. **Hardware check (≤5 s).** Detect vendor, model, driver, VRAM or unified memory, disk, AVX2 and OS. Show a plain-language tier card with per-preset fps estimates and a confidence level. If the driver is outdated, link straight to the fix.
3. **Hint at one-time GPU warm-up.** ROCm/MIOpen compiles kernels on first use ([AMD](https://rocm.blogs.amd.com/artificial-intelligence/comfyui-radeon-9000/README.html)), so show "Optimising for your GPU (one-time)" rather than a screen that looks frozen.
4. **Two download packs.**
   - "Essentials": small, works immediately.
   - "Studio quality": several GB (diffusion models).
   - For both: show each model's licence before download (as LocalSR does). Downloads resume, have a mirror fallback, are checksummed, and run in the background.
5. **Built-in self-test.** Run a bundled 5-second sample and show the split result in under 60 seconds.
6. **Probe card on import.** Flag interlacing, variable frame rate, HDR/colour range, rotation, audio and subtitle tracks, and timecode, and set fixes automatically.
7. **Presets by intent.** VHS/DVD, Film scan, Phone, Anime, AI-generated clip, Screen recording, each with Fast / Balanced / Best. Model names stay under "Advanced".
8. **Preview.**
   - Frame split slider, side-by-side, hold-to-compare, 200–400% zoom.
   - A/B between two presets.
   - A **3–5 second clip preview to check flicker** (single frames hide it).
   - Auto-pick the hardest frames: faces, text, fast motion.
9. **Estimates before rendering.** Time as a p50–p90 range, output size, temp disk space, peak VRAM.
10. **Preflight checks.** Container/codec compatibility (the Topaz audio case), disk space, battery.
11. **Queue.**
    - Pause and resume that survive app restarts and crashes, via chunk checkpoints.
    - Automatic retry with backoff.
    - If a chunk runs out of memory, shrink the tile size and retry. Never crash.
    - **Never delete output.** If muxing fails, keep the video stream.
    - Stop the machine sleeping; optional "then sleep or shut down".
    - OS notifications plus tray and taskbar progress.
12. **Done screen.** Export a comparison clip for sharing (the growth loop) and write the settings into the file's metadata (Topaz added this in 1.7.2).

**Accessibility, languages, theme**
- Target WCAG 2.2 AA. Make the split slider an ARIA slider driven by arrow keys, and announce progress politely through `aria-live`, throttled.
- Respect reduced motion. Never show status by colour alone.
- Use ICU MessageFormat for plurals, with CJK font fallbacks.
- Launch with en, zh-Hans, ja, ko, tr, es, pt-BR and de.
- Default the viewer to neutral dark grey so the UI colour does not bias how the image looks, with light and system themes available.

## 4) Packaging for agents (CLI, MCP, skill)

**Patterns that work today**
- ffmpeg `-progress` gives machine-readable progress ([docs](https://ffmpeg.org/ffmpeg.html)).
- HandBrakeCLI `--json` logs progress as JSON and exports presets as JSON ([docs](https://handbrake.fr/docs/en/latest/cli/command-line-reference.html)).
- HyperFrames, 110,574★ since 2026-03 ([repo](https://github.com/heygen-com/hyperframes)): the CLI is non-interactive by default and offers four entry points (browser, desktop, CLI, MCP).

**Proposed CLI**
`app doctor | probe | models {list,pull,verify,import} | presets | preview | estimate | run [--resume] | jobs {list,pause,resume,cancel,logs} | bench [--share] | serve | mcp`

- Every command takes `--json`.
- `run --events ndjson` emits typed events: `job.created`, `stage.started`, `progress` (frames, fps, eta_s, scene, vram_peak_mb), `warning` (e.g. "oom_recovered: tile 512→384"), `checkpoint`, `job.completed` (outputs, metrics), `job.failed` (code, retryable, remediation).
- Stable exit codes; honour `NO_COLOR`; job IDs are idempotent so resume is safe.

**MCP server (spec 2026-07-28)**
- The core is now stateless. Tasks became the `io.modelcontextprotocol/tasks` extension (poll with `tasks/get`). Multi-round-trip requests (MRTR) replace server-initiated elicitation. Roots is deprecated ([MCP blog](https://blog.modelcontextprotocol.io/posts/2026-07-28/)).
- **Proposed tools:**
  - `system_info`, `probe_media`, `list_presets`
  - `recommend` (goal → preset + estimate)
  - `render_preview`: returns before/after images so the agent can check the result itself, like the `look` tool in [mcp-for-blender](https://github.com/ahujasid/mcp-for-blender) (40,093★)
  - `estimate_job`, `start_job` (returns a handle), `get_job`, `control_job`, `list_jobs`
  - `list_models`, `pull_model`: ask for confirmation via MRTR before multi-GB downloads or jobs over 30 minutes
- **Safety:** localhost only, Kinolift's own folder allowlist (since Roots is deprecated), never overwrite the source.
- How MCP Apps' interactive UI would work inside the chat client is **UNVERIFIED**.

**Agent skill**
- Agent Skills was donated to the Linux Foundation's Agentic AI Foundation on 2026-10-22: 70+ platforms, 1M skills published ([Anthropic](https://www.anthropic.com/news/donating-agent-skills-to-the-agentic-ai-foundation)).
- Ship a `SKILL.md` covering:
  - Workflow: probe → preview → estimate → confirm → render → verify.
  - A footage-type → preset table.
  - Error codes with fixes.
- Distribute via `npx skills add` / `gh skill install`, as [remotion-dev/skills](https://github.com/remotion-dev/skills) (9,811★) does, and via the Claude and Codex plugin marketplaces, as HyperFrames does.

## 5) Launch assets: five README examples to copy

1. **[Upscayl](https://github.com/upscayl/upscayl):** install badges per OS, demo video, comparisons file, FAQ aimed at the top support issues.
2. **[HyperFrames](https://github.com/heygen-com/hyperframes):** hero video, "four ways to use it" table, skills-first quickstart, honest comparison table against Remotion.
3. **[uv](https://github.com/astral-sh/uv):** one benchmark bar chart ("10–100x faster") backed by a reproducible BENCHMARKS.md.
4. **[LocalSR](https://github.com/HerRei/local-upscale):** an honest pixel-crop split image with the processing explained in the caption, plus "Limits" and "What leaves your computer" sections.
5. **[NextGenUp](https://github.com/riponcm/nextgenUp):** hero GIF, big per-platform download buttons with a hint for Intel vs Apple Silicon Macs, feature table against Topaz, Upscayl and Video2X.

Also useful: the VRAM-tier guidance in the [SeedVR2 node README](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler) (≤8 GB GGUF, 12–16 GB FP8, 24 GB+ FP16). "Any GPU" positioning has landed before: QualityScaler got 99 points on HN ([thread](https://news.ycombinator.com/item?id=33485830)).

**Demo pattern**
- A 6–10 second looping split-wipe on **public-domain footage only** (NASA, Prelinger, Library of Congress).
- A "VHS → 4K" story.
- A hardware montage with on-screen fps: RTX, Radeon, Arc, an M1 Air, an Intel Mac.
- A benchmark table: preset × hardware tier, with fps, peak VRAM and quality metrics.
- Kinolift's own fps and VRAM figures must be measured before launch; none were verified in this research.

## Prioritized feature list

**v1 (must ship)**
1. `doctor` hardware detection, tier recommendation, and a full fallback chain down to CPU, with no out-of-memory crashes.
2. A fast path that needs no Python, plus an optional diffusion model pack.
3. Six intent presets with Fast / Balanced / Best.
4. Frame and clip preview with slider, side-by-side, A/B and zoom.
5. Time, disk and VRAM estimates, plus preflight compatibility checks.
6. Checkpointed queue: pause/resume across restarts, auto-retry, salvage partial output, never delete.
7. Faithful I/O: audio, subtitles, chapters, timecode, rotation, variable frame rate, colour range and HDR tags. Pro codecs, with hardware encoders falling back to software.
8. Model manager: licences shown, checksums, mirrors, offline import.
9. Notifications, sleep prevention, actions when the queue finishes.
10. Diagnostics bundle that pre-fills a GitHub issue; error codes with fixes.
11. CLI with JSON / NDJSON output, the core MCP tools, and `SKILL.md`.
12. Eight languages, WCAG AA, dark/light themes.
13. Signed and notarized builds, signed auto-update, winget / brew / Flathub / AppImage / deb.
14. Shareable comparison export.
15. Built-in benchmark with a shareable card. Topaz users already post benchmark threads ([forum](https://community.topazlabs.com/t/topaz-video-1-8-x-user-benchmarking-results/106168)).

**Later (v1.x–v2)**
- Frame interpolation, stabilization, SDR→HDR, grain synthesis, face-aware restoration.
- Dust and scratch removal, colorization.
- Resolve, Premiere and OFX plugins.
- Watch folders, multi-GPU, a headless LAN worker, optional cloud GPU you bring yourself.
- Community presets, custom model import, quality-metrics dashboard.
