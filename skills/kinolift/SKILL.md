---
name: kinolift
description: Restore and upscale videos locally with Kinolift (Real-ESRGAN models on any GPU, FFmpeg for decoding and encoding). Use when the user wants to upscale, sharpen, clean up, deinterlace or re-encode a video file on their own machine, compare a frame before and after restoration, or estimate how long such a job takes. Works through the Kinolift MCP server (tools such as probe_media, preview_frame, start_job) or the kinolift command line.
---

# Kinolift

Kinolift restores and upscales video files on the user's own computer. It
decodes with FFmpeg, runs an upscaling model on the GPU (or the CPU), encodes
the result, keeps the audio, subtitles and chapters, and then checks the
output frame by frame against the source's timeline. It never changes the
source file.

## When to use it

- The user wants a video made larger or sharper: old home videos, DVD or VHS
  captures, low-resolution downloads, animation.
- The user wants compression noise or grain cleaned up while keeping the size
  (`--scale 1`).
- An interlaced recording (DV, DVD, broadcast) must be deinterlaced, or a
  video re-encoded with a verified round trip (`--model none`).
- The user asks what a frame would look like restored, or how long a job
  would take.

Do not use it for still photos (one-frame videos work, but an image tool is
better), for videos the user only wants trimmed or converted (plain FFmpeg
does that), or for generating new footage.

## Workflow

Follow these steps in order. Each step lists the MCP tool and the CLI command.

1. **Check the machine** once per session, or when a job fails with a GPU or
   FFmpeg error.
   MCP: `system_info`. CLI: `kinolift doctor --json`.
   It reports FFmpeg, the working encoders, the GPUs (and which one is the
   default) and the models found.

2. **Probe the video**: size, frame rate, duration, interlacing, HDR, streams.
   MCP: `probe_media {"path": "film.mkv"}`. CLI: `kinolift probe film.mkv --json`.
   Use it to pick the model and the scale (see the table below) and to tell
   the user what you found (for example "720×480 DVD, interlaced, 1 h 32 min").

3. **Preview one frame** with the options you intend to use, and show it.
   MCP: `preview_frame {"path": "film.mkv", "time_s": 600, "model": "general"}`
   returns the source frame and the restored frame as two images, at the same
   size, plus the timing and an estimate. Use `"view": "detail"` to see the
   middle of the picture at full size when the whole frame is too small to
   judge. Full-size 16-bit PNGs are listed under `files`.
   CLI: `kinolift preview film.mkv --at 10:00 -m general --side-by-side -o compare.png`
   (or `--split` for one picture, left half source and right half result).
   Pick a moment with detail: faces, text, foliage. The default moment is a
   tenth of the way in, which skips most opening titles. Try a second model
   when the user is unsure, and let them choose.

4. **Estimate and confirm.** The preview's `estimate` is measured, not
   guessed: the model's time per frame on this frame, times the number of
   frames, plus one decode of the whole source for the analysis.
   Decoding and encoding run alongside the model and are not included, so the
   real time can be somewhat longer; say "about" and quote the estimate's
   `method` if asked. When `rate_varies` is true the source's frame rate
   varies (screen or phone recordings) and the estimate is an upper bound:
   say "up to". **When the estimate is longer than a few minutes, tell
   the user the expected time, the output size and the output file name, and
   wait for their go-ahead before starting.** Also confirm before replacing an
   existing file (`overwrite`).

5. **Run.**
   MCP: `start_job {"input": "film.mkv"}` (the `general` model at ×2 within
   4K; add `model`, `scale`, `to` or `denoise` as chosen) returns at once
   with a `job_id`. Then call `wait_job {"job_id": "job-1", "timeout_s": 50}`
   again and again until `state` is `done`, `failed` or `cancelled` (it
   returns when the job ends or the time runs out, and sends progress
   notifications if your client gives a progress token), or `get_job` now and
   then. Keep `timeout_s` below your client's request timeout, which is often
   60 s: a longer wait makes the client give up on the call although the job
   is fine. The default is 25 s. One job renders at a time; later jobs wait in a
   queue (`queue_position`). `list_jobs` shows them all; `cancel_job` stops
   one, removes its unfinished files and keeps its finished work, so that
   `start_job` with the same arguments resumes it.
   CLI: `kinolift run film.mkv` (add `--json` for one JSON event per
   line). Exit code 0 is success; see the exit codes below.
   The output defaults to `<name>.kinolift.mkv` next to the input.

6. **Verify and report.** A finished job's `report` (MCP) or `done` event
   (CLI) says what was written: size, codec, frames, time taken, and the
   check's result. Tell the user the output path, its resolution and how long
   it took, and mention any findings (for example that HDR metadata had to be
   dropped, or that the source ended early). If the user wants to see the
   result, preview a frame of the output with `preview_frame` and
   `"model": "none"`.

## Choosing a model and options

| Footage | Model | Options |
|---|---|---|
| Real-world video: home movies, DVD, VHS captures, phone or web video | `general` (default) | `--scale 2` (default); `--denoise 0.2` to keep more grain, `1` to remove the most |
| Very noisy or heavily compressed real-world video | `general` | `--denoise 0.8` to `1` |
| Animation, cartoons, anime, drawn content | `anime` | `--scale 2`, `3` or `4` (each has its own model) |
| Stills-like footage where quality matters more than time (slides, slow pans, short clips) | `general-hq` | much slower than `general`: preview first and check the estimate |
| Anime where quality matters more than time | `anime-hq` | slow |
| Clean up without enlarging | `general` | `--scale 1` |
| Fit a target size (keeps the shape) | any | `--to 1080p`, `--to 4k` or `--to 3840x2160` instead of `--scale` |
| Deinterlace or re-encode only | `none` | |

- Without `--scale` or `--to`, the default stays within 4K: a source that ×2
  would push past 3840×2160 is enlarged less. An explicit `--scale` or `--to`
  is always honoured.
- `list_models` (MCP) or `kinolift models --json` (CLI) lists the models, the
  aliases, each model's speed class and licence. Any exact model name, or the
  path of a model's `.json` sidecar, works wherever an alias does.
- Interlaced sources are deinterlaced automatically; telecined film is
  restored to its original frames. Do not pass `deinterlace: false` /
  `--no-deinterlace` unless the user asks.
- Leave `device`, `tile`, `concurrency` and `precision` alone unless a job
  fails with a GPU memory error (then try a smaller `tile`) or the user asks
  for the CPU (`device: "cpu"`, very slow).
- Codec and quality: the default (`quality: "high"`, codec chosen to keep the
  source's bit depth and HDR) suits almost everyone. Use `"archival"` for
  masters and `"compact"` for sharing. The output's extension picks the
  container: `.mkv` (default), `.mp4` or `.mov`.
- A job renders in segments of about ten seconds. A job that stops (cancel,
  Ctrl-C, a crash, a failure) keeps its finished segments in a hidden folder
  next to the output, `.<output name>.kinolift`; started again with the same
  input, output and options it resumes from them and ends with the same file.
  Another device or tile size is fine. To start over, pass `restart: true` /
  `--restart`; to free the space instead, delete that folder.

## Errors

Every error has a stable `code`, a `message` and a `hint` saying what to do.
MCP tools return them as `{"error": {"code", "message", "hint"}}` in a result
marked as an error; the CLI prints them, or `{"error": {...}}` with `--json`.
Read the hint first; it is written for the user and usually names the fix.

| Code | What to do |
|---|---|
| `input_not_found`, `input_not_a_file`, `invalid_path` | Check the path. Paths are relative to the folder the server (or the command) runs in; use an absolute path when unsure. |
| `output_exists` | Ask the user whether to replace it (`overwrite: true` / `--overwrite`) or choose another name. |
| `output_is_input` | Choose a new output name. The source is never modified. |
| `output_in_use`, `input_in_use`, `output_busy` | Another job writes that file, or reads the file you want to write. Wait for it (`wait_job`), or choose another name. |
| `output_folder_missing`, `output_is_folder`, `output_not_writable` | Choose a folder that exists and can be written to, and give a file name. |
| `invalid_arguments` | A tool argument is misspelt or of the wrong type; the hint lists the arguments the tool takes. |
| `unknown_tool` | Call one of the tools `tools/list` names. |
| `invalid_job` | The request cannot be a job: usually an output name that does not end in `.mkv`, `.mp4` or `.mov`, or a source too large to process. Fix the output name; the message says what is wrong. |
| `invalid_request` | A model setting is not valid here, such as a `device` that does not exist. Use `auto`, `gpu`, `cpu` or `gpu:N` with N as `system_info` lists the GPUs, and check `tile`, `concurrency` and `precision`. |
| `invalid_option` | An option is out of range (`scale` 1 to 4, `denoise` 0 to 1, `tile` 48 to 8192, `concurrency` 1 to 8), `scale` and `to` were both given, or `denoise` was given for a model without a weak-denoise twin (only `general` has one). Fix the option. |
| `option_needs_model` | `denoise`, `device`, `tile`, `concurrency` or `precision` was given with `"model": "none"`. Leave them out, or name a model. |
| `time_out_of_range` | The preview moment is outside the video; probe it for the duration. |
| `model_not_found` | Use a name from `list_models`, or install the model. |
| `bad_model` | The model's files are damaged; reinstall it. |
| `out_of_memory`, `does_not_fit` | The GPU ran out of memory. Close other GPU programs, try a smaller `tile`, a lighter model, or the CPU. |
| `vulkan_unavailable`, `gpu_unusable`, `device_lost`, `inference_failed` | GPU or driver trouble. Run `system_info`, update the driver, or use `device: "cpu"`. |
| `doctor_timeout` | The system check (`system_info`) did not finish; a GPU driver may hang. Run `kinolift doctor` in a terminal to see where it stops. |
| `ffmpeg_not_found`, `ffmpeg_too_old`, `ffmpeg_incomplete`, `ffmpeg_mismatch`, `ffmpeg_unusable`, `ffmpeg_spawn_failed` | Install FFmpeg 7.1 or newer (Kinolift does not include it), or point `KINOLIFT_FFMPEG_DIR` / `--ffmpeg-dir` at a folder with `ffmpeg` and `ffprobe` from the same build. |
| `no_encoder`, `unknown_encoder`, `encoder_codec_mismatch`, `container_codec_mismatch` | Leave the encoder to Kinolift, or pick another codec or container; `system_info` lists the encoders that work. |
| `no_video_stream`, `video_stream_not_found` | The file has no such video stream; probe it and pick a `video_stream` index. |
| `input_unreadable`, `truncated_frame`, `frame_transport_failed`, `timeline_mismatch`, `timestamp_discontinuity` | The file is damaged, incomplete or oddly joined. Follow the hint: usually remux it first with FFmpeg, then restore the result. |
| `stream_format_changes`, `dolby_vision_no_base_layer`, `unsupported_color_matrix`, `unsupported` | The video needs converting first; the hint says how. |
| `job_mismatch` | A stopped job for this output was started with other options, and its finished work would not match. Ask the user: run it with the options it was started with (the message names the difference) to resume, or start over with `restart: true` / `--restart`, which discards that work. |
| `job_newer`, `job_version_changed`, `job_encoder_gone` | A stopped job for this output was started by a newer Kinolift, by one that renders differently, or with an encoder that no longer works. Follow the hint: usually start over with `restart: true` / `--restart`. |
| `job_folder_unsafe` | The job folder next to the output (`.<output name>.kinolift`) is a link, not a folder, or belongs to another user. Choose another output name, or ask the user to look at that folder. |
| `segment_invalid` | A kept segment does not fit the others; it is rendered again on the next run. Run the same job again, or start over with `restart: true`. |
| `output_disk_full` | The disk filled up while writing; the message says how much was written. Free space, or write elsewhere (`output`), or use `quality: "compact"`. Finished segments are kept: run the same job again to resume. |
| `work_dir_unavailable` | The temporary folder cannot be used. Set `TMPDIR` (`TMP` or `TEMP` on Windows) to a folder that exists and can be written to. |
| `verify_failed` | The output was written but its check failed; it is kept for inspection, and so are the job's segments, each checked again. Running the same job again renders the damaged ones again and replaces that output. Report it with the probe of the source if it fails again. |
| `output_kept` | The finished video is kept under the name in the message; nothing was deleted. |
| `cancelled` | The job was stopped (by `cancel_job`, Ctrl-C or the server shutting down). Its finished work is kept: start it again with the same arguments to resume. |
| `unknown_job` | Use a `job_id` from `list_jobs`. Jobs are forgotten when the server stops. |
| `server_stopping` | The server is shutting down; start a new session. |
| `ffmpeg_failed`, `ffmpeg_timeout`, `io_error`, `ffmpeg_output_unreadable` | Check free disk space and that the source plays; then report it with the source's probe. |
| `internal_error` | A bug in Kinolift; report it with the message. |

Results can also carry **findings** (`code`, `severity`, `message`): notes
such as `gpu_shared` (a job was rendering, so a preview's timing is slower than
it would be alone), `hdr_metadata_dropped`, `deinterlace_disabled`,
`chroma_reduced` (the output stores colour more coarsely than the source),
`empty_stream_dropped` (an audio or subtitle track with nothing in it is left
out), `kept_within_uhd` (the default ×2 was reduced to stay within 4K),
`output_past_uhd` (the output is larger than 4K), `disk_space_low` and
`stale_partial_kept` (an unfinished video of an earlier job was set aside
under a visible name). Findings about resuming: `resumable` (a stopped job
kept its work; the message names the folder and its size), `resumed`,
`job_restarted`, `segment_redone`, `job_replanned`, `job_tools_changed` (the
kept segments were made with another FFmpeg or Kinolift), `job_record_unreadable`
and `job_folder_left`. Pass on warnings to the user.

CLI exit codes: `0` done, `1` failed (the error says why), `2` wrong command
line, `3` the output was written but failed verification (kept for
inspection), `130` stopped by Ctrl-C or a signal (unfinished files removed,
finished work kept for resuming).

## Installing the MCP server

Kinolift's server speaks the Model Context Protocol on stdin and stdout; it is
the `kinolift mcp` command. Paths in tool calls are resolved against the
folder it starts in.

Claude Code:

```sh
claude mcp add kinolift -- kinolift mcp
```

Other MCP clients (Claude Desktop, Cursor, and the like) take a JSON entry
such as:

```json
{
  "mcpServers": {
    "kinolift": {
      "command": "kinolift",
      "args": ["mcp"]
    }
  }
}
```

Use the full path of the `kinolift` program as `command` when it is not on
the PATH. Global options go before `mcp`, for example
`"args": ["--models-dir", "models", "mcp"]` or `["--ffmpeg-dir", "ffmpeg", "mcp"]`.
Logs go to stderr (`-v`, `-vv` or `KINOLIFT_LOG=debug` for more).
