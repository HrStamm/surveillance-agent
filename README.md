# Doorwatch

AI statement: this repository was built with Claude Code. An orchestrating model planned and reviewed the work, and subagents wrote the code and the tests from a written build specification.

## 1. What this is

Doorwatch is a proof of concept. It watches short home-camera clips and draws on the picture what it thinks is happening: tracked people with pose skeletons, a running activity guess, and a state that moves from NORMAL to SUSPICIOUS to ALERT. The on-screen text is Danish, where the alert state reads INDBRUD.

The pipeline has two tiers. A pose model (RF-DETR Keypoint) runs on every frame and a tracker follows each person. About once per second a local vision language model (Gemma 4 through Ollama) looks at four recent frames and names one activity from a closed list. A state machine turns those answers into the state on screen. Everything runs on one laptop. No frame leaves the machine.

Two rules shaped the design. The first is that nothing looks ahead: what is on screen at time T is computed from frames at or before T, and tests enforce it. The second is that latency is shown: a judgement appears on screen only after the time the model took to make it.

![The alert frame of the demo video](assets/img/still_alert.jpg)

The footage is staged stock video. It is not real camera footage.

## 2. How to run it

You need Python 3.12, uv and Ollama with the model `gemma4:e4b`. ffmpeg is used when it is installed. Otherwise the copy that ships with the Python packages is used. The pose model downloads its weights, about 156 MB, the first time it runs.

```
uv sync
uv run doorwatch doctor
uv run doorwatch all
```

`doctor` checks the environment and says what is missing. `all` fetches the clips listed in `configs/clips.yaml`, runs every stage for the dev clips, and writes the annotated videos to `outputs/render/` and the final video to `outputs/final/doorwatch_4x5.mp4`. Add `--holdout-run` to include the holdout clips. Each stage also has its own command: `fetch`, `ingest`, `probe`, `perceive`, `cues`, `reason`, `fuse`, `render`, `eval` and `final`. Each stage caches its result, so it reruns only when its inputs or its settings changed.

The tests need no footage, no model weights and no Ollama.

```
uv run pytest -q
```

## 3. How to add a clip

Put the file in `data/raw/` and add one entry to `configs/clips.yaml`. Nothing else is needed. The entry names the file, says whether the camera is static, and gives the expected outcome that the evaluation compares against. For a static camera an entry zone can be drawn as well. `uv run doorwatch probe <clip_id>` writes a frame with grid lines to `outputs/vetting/<clip_id>/grid.jpg`, which makes it easy to read off the corner coordinates. Then run `uv run doorwatch all --holdout-run`.

All tunable values are in `configs/default.yaml`. There is one configuration for all clips. The prompt for the language model is a text file in `configs/prompts/`.

## 4. Limitations

The result is weaker than the video suggests, and it is worth saying how. The system was tested on nine staged stock clips: three break-ins, two clips of a masked person peering through a window, and four deliveries. It raised no alarm on any of the four deliveries. It flagged both peering clips as suspicious. It raised the alarm on one of the three break-ins and stopped at "suspicious" on the other two. The one it caught is a clip the prompt was tuned on. That is not evidence that it detects break-ins.

At the same time, the setup has some important limitations. First, every clip is acted. The break-ins are caricatures with balaclavas and flashlights at night, while the deliveries are in daylight. Second, the sample is tiny and all nine clips come from the same stock series, so the clips held back for testing are not independent of the ones used for tuning. Third, the system is not live. A judgement takes one to two seconds when the language model has the machine to itself, and about three seconds when the pose model runs at the same time. Finally, the system recognises nobody, by design. It cannot tell a resident from a stranger.

The demo video shows the break-in clip that worked. It is not a representative sample.

## 5. Footage credits

All clips are from Mixkit. Each clip page carried the label "Mixkit Stock Video Free License" on 29 December 2026. The raw files are not in this repository, because the licence does not allow redistributing them. `doorwatch fetch` downloads them.

| Clip | Title on Mixkit | Used for |
|---|---|---|
| [31372](https://mixkit.co/free-stock-video/two-thieves-recorded-on-a-security-camera-31372/) | Two thieves recorded on a security camera | tuning, and the demo video |
| [31375](https://mixkit.co/free-stock-video/silent-thief-peeking-inside-a-house-31375/) | Silent thief peeking inside a house | tuning |
| [31155](https://mixkit.co/free-stock-video/delivering-a-package-to-the-door-of-a-house-31155/) | Delivering a package to the door of a house | tuning |
| [31137](https://mixkit.co/free-stock-video/postman-delivering-envelopes-to-a-person-at-home-31137/) | Postman delivering envelopes to a person at home | tuning |
| [31377](https://mixkit.co/free-stock-video/a-man-stealthily-stealing-artifacts-from-a-house-31377/) | A man stealthily stealing artifacts from a house | testing |
| [31376](https://mixkit.co/free-stock-video/thief-is-surprised-by-the-police-when-stealing-31376/) | Thief is surprised by the police when stealing | testing |
| [31379](https://mixkit.co/free-stock-video/silent-thief-leaning-out-of-a-house-window-31379/) | Silent thief leaning out of a house window | testing |
| [31138](https://mixkit.co/free-stock-video/parcel-clerk-with-a-package-on-a-dolly-31138/) | Parcel clerk with a package on a dolly | testing, and the demo video |
| [31297](https://mixkit.co/free-stock-video/woman-at-the-door-of-her-house-receives-a-parcel-31297/) | Woman at the door of her house receives a parcel by mail | testing |

The stills in `assets/img/` are frames from clips 31372 and 31138 with the overlay drawn on them. The fonts in `assets/fonts/` are Inter and JetBrains Mono, both under the SIL Open Font License. Their licence texts are next to them.
