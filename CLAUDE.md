# Doorwatch

A proof of concept that watches short home-camera clips and draws what it thinks is happening on the picture:
tracked people with pose skeletons, a running activity guess, and a state that goes NORMAL, SUSPICIOUS, ALERT.
The one deliverable that matters is a short 4:5 video for a LinkedIn post. Everything else exists so that video is real.

The full specification is `docs/BUILD_SPEC.md`. It is never edited. Deviations go into `docs/DECISIONS.md`.
`docs/` is ignored by git on the owner's decision: it stays on this machine. Never `git add -f` anything in it.

## Commands

```
uv sync                         # install (Python 3.12, everything goes through uv)
uv run doorwatch doctor         # environment check; every later step assumes it passes
uv run doorwatch all            # rebuild everything for the dev clips (--holdout-run adds the holdout clips)
uv run doorwatch eval           # evaluate from cached states; the only command that reads expected labels
uv run pytest -q                # tests: no footage, no model weights, no Ollama needed
uv run ruff check .             # lint
uv run ruff format <files>      # format only the files you touched
```

## Pipeline map

| Stage | Command | Code | Output in `outputs/cache/<clip_id>/` |
|---|---|---|---|
| 0 ingest | `ingest`, `probe` | `io/` | `source.mp4`, vetting sheets in `outputs/vetting/` |
| 1 perception | `perceive` | `perception/` | people, track ids, 17 smoothed keypoints per frame |
| 2 cues | `cues` | `cues/` | pose and zone based cue events |
| 3 reasoner | `reason` | `reasoning/` | one activity decision per window, with measured latency |
| 4 fusion | `fuse` | `fusion/` | one `FrameState` per frame |
| 5 render | `render` | `render/` | `outputs/render/<clip_id>.mp4` |
| 6 final cut | `final` | `render/final_cut.py` | `outputs/final/doorwatch_4x5.mp4`, `poster.png` |
| 7 eval | `eval` | `eval/` | `outputs/eval/eval.json` |

Contracts: `src/doorwatch/schemas.py`. Config: `configs/default.yaml` mirrored by `config.py`. Paths: `paths.py` only.
Each stage package has a `stage.py` with the runner that `cli.py` calls. `cli.py` stays thin.
A stage never runs its upstream stage: it refuses with `StaleUpstreamError` and names the command to run.
Caches do not see code changes. After changing stage code, rerun that stage with `--force`.

## Rules that are not negotiable

Honesty
- Causal only: what is on screen at time T comes from frames at or before T. No centred filters, no look-ahead.
- A reasoner decision becomes visible only after the time the model really took (`visible_from_t`).
- One configuration for all clips. No clip ids anywhere in `src/` or in prompt files.
- Stage code never sees `expected` or `split` from the manifest. Stages get a `ClipSource`. Only `eval` reads `expected`.
- Holdout clips: `reason`, `fuse` and `all` skip them unless `--holdout-run` is given. Tune on dev clips only.
- The holdout run was made on 2026-12-29 (`outputs/eval/holdout_runs.jsonl`). Do not change decision logic,
  prompts or thresholds and rerun it: a new evaluation needs new clips, not a second try on these.
- Every number on screen or in the report is computed from cached pipeline output. Nothing is typed in.
- Counts, not percentages ("3 of 4 clips"). Failures stay in the report. Staged footage is labelled as staged.

Footage
- Only the stock candidates in spec section 7 and files the owner puts in `data/raw/`. Never footage of real incidents.
- Only clips with `publish_ok: true` may appear in rendered output that leaves the machine.
- `data/raw/` and `outputs/` are never committed. Downloads only through `doorwatch fetch`.

Privacy
- No face recognition, no identity, no demographic attributes: not in prompts, logs or on screen.
- Clothing alone is never evidence. On-screen activity text comes from the closed vocabulary in `i18n.py`.
- Free text from the model is logged, never rendered.

## Working in this repo

- Python 3.12, full type hints, pydantic v2 for data, `logging` instead of `print` in library code.
- Frames inside the pipeline are RGB `uint8` numpy arrays. Convert deliberately at every OpenCV boundary (BGR).
- All on-screen text is drawn with Pillow and the TTFs in `assets/fonts/`. `cv2.putText` cannot draw æ, ø, å.
- `cv2` and `torch` arrive through `trackers`, `supervision` and `rfdetr`. Never add `opencv-python-headless`.
- Import heavy libraries (`torch`, `rfdetr`, `matplotlib`, `ollama`) inside functions, so tests and `--help` stay fast.
- Tests use synthetic frames, synthetic keypoints and hand-written decisions from `tests/conftest.py`.
- Several subagents may work in this tree at once. If a test outside your files fails, report it, do not fix it.
- Do not run `graphify`. The orchestrator does that.

## Library pitfalls we actually hit

- `trackers` 2.7: `lost_track_buffer` counts 30 fps frames whatever the clip's rate, and only detections at or
  above `high_conf_det_threshold` can start a track. `sv.ByteTrack` is gone, use `trackers.ByteTrackTracker`.
- The tracker returns rows in another order and with id -1 for unconfirmed ones. Carry `src_idx` through it.
- RF-DETR Keypoint: people are `class_id` 1, and one person can come back as several overlapping boxes.
  `suppress_duplicates` in `perception/tracking.py` merges them before tracking. Do not remove it.
- Ollama enforces the enum of a JSON schema but not numeric ranges. Validation and the retry catch those.
- `imageio-ffmpeg` has no ffprobe. `io/video.py` falls back to parsing ffmpeg output.
- ffmpeg 9 ignores `-color_primaries` and `-color_trc` on output; `VideoWriter` tags BT.709 with `setparams`.
- Library progress bars use carriage returns: pipe through `tr '\r' '\n'` before `tail` or `grep`.
- The shell is zsh: an unquoted `$var` is not split into words.

## Git workflow

The bootstrap build is finished. This repo has history, so every change, however small, follows these rules:

1. Never commit on `main`. Start from an up-to-date `main` (`git switch main`, then `git pull --ff-only` if there is a remote) and create a branch: `git switch -c <type>/<short-slug>`, where type is feat, fix, chore, docs or refactor.
2. Commit regularly: after every completed step that leaves the tests green. Small commits with Conventional Commit messages, so the owner can follow the work commit by commit.
3. Never merge, never force-push, never rewrite history, never open a pull request. When the task is done, push the branch if a remote exists and tell the owner the branch name. The owner opens the pull request and merges it himself.
4. Never commit `data/raw/`, `outputs/`, model weights or `.env`.

## Who does what

- The main session is the orchestrator and should run on Fable (`claude --model fable`). If you are the main session and you are not Fable, say so before doing anything else.
- All code under `src/` and `tests/` is written by the `implementer` subagent, which runs on Sonnet (`.claude/agents/implementer.md`). The orchestrator plans, briefs, reviews, runs the gates, looks at rendered frames, edits configs and docs, and owns git.
- If you are a subagent: you never run git commands that write, and you touch only the files your brief gives you.
