# Demo video

A three-minute overview of the Inventory Simulation and Optimization blueprint: the
supply chain problem, the simulator, agents with deterministic verifiers, results from the
example solutions, and running many experiments at once.

- [final/demo-video-4k.mp4](final/demo-video-4k.mp4): 3840x2160, 30 fps, 2:57, burned-in captions
- [final/demo-video-1080p.mp4](final/demo-video-1080p.mp4): a smaller copy for sharing
- [final/demo-video.srt](final/demo-video.srt): the captions as a separate file

Everything in the video is built from the files in this folder: the narration audio, the
scene code, and the real Arena Dashboard recorded against a scripted backend. Nothing is
edited by hand.

## Generate the video

```bash
docs/demo-video/GENERATE.sh
```

The script runs five commented steps and takes about 10 minutes, most of it rendering clips.
It needs `node`, `uv`, `python3`, `ffmpeg`, Playwright's Chromium, the NVIDIA Sans fonts, and
network access (the Dashboard loads its web libraries from a CDN).

## What's here

| Path | What it holds |
|---|---|
| [script.md](script.md) | The narration, section by section, and the plan for each section's visuals |
| [ASSETS.md](ASSETS.md) | Every source file and output, and how to re-render single pieces |
| `GENERATE.sh` | Builds the whole video |
| `audio/` | The voice-over: one take per section and the sentence timings (`alignment.json`) |
| `slides/` | Slide backgrounds and `build_text.mjs`, which draws the slide text |
| `visuals/` | Diagram images exported from Lucid |
| `animation/` | The scenes for sections 1 to 3, and the Dashboard recorder for sections 3 to 5 |
| `edit/` | The edit: timing plan, captions, and final assembly |
| `clips/` | Each scene rendered on its own (`clips/`) and fitted to the narration (`clips/timed/`) |
| `final/` | The finished video |

## Common changes

- **Slide text** (titles, headings, talking points): edit `TEXT` in `slides/build_text.mjs`.
- **Captions or the on-screen disclaimer**: edit `CAPTIONS` or `DISCLAIMER` in `edit/plan.py`.
- **Timing** (pauses between sentences, when a visual beat lands): edit `PAUSES` or the
  segment anchors in `edit/plan.py`.
- **Narration**: re-voice the section, replace its file in `audio/takes/`, and update its
  sentence times in `audio/alignment.json`.
- **Diagrams**: edit them in Lucid and export over the images in `visuals/`.

Then run `GENERATE.sh` again.
