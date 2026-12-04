# Demo video

A three-minute overview of the Inventory Simulation and Optimization blueprint: the
supply chain problem, the simulator, agents with deterministic verifiers, results from the
example solutions, and running many experiments at once.

Two cuts share the same narration and footage:

- **Main cut**: [final/demo-video-4k.mp4](final/demo-video-4k.mp4) (3840x2160, 30 fps, 3:02) with
  burned-in captions, and a [1080p copy](final/demo-video-1080p.mp4) for sharing
- **Callout cut**: [final/demo-video-callouts-4k.mp4](final/demo-video-callouts-4k.mp4) and its
  [1080p copy](final/demo-video-callouts-1080p.mp4), without captions, with key details called out in
  a white box over a green bar (the video template's overlay)
- [final/demo-video.srt](final/demo-video.srt): the captions as a separate file

Everything in the video is built from the files in this folder: the narration audio, the
scene code, and the real Arena Dashboard recorded against a scripted backend. Nothing is
edited by hand.

## Present the introduction live

Open [the standalone HTML slideshow](../demo-slideshow.html) directly in a browser.
It contains the supply-chain and simulator animations, presenter notes, playback
controls, and a handoff to the live Arena Dashboard. All animation code and images
are embedded; copy just the HTML file to another machine. It needs no webserver,
internet connection, or video player. Arena must already be running for the live
handoff. See [slideshow controls and rebuilding](slideshow/README.md).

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
| `final/` | The finished videos (both cuts) |

## Common changes

- **Slide text** (titles, headings, talking points): edit `TEXT` in `slides/build_text.mjs`.
- **Captions, callouts or the on-screen disclaimer**: edit `CAPTIONS`, `CALLOUTS` or `DISCLAIMER` in
  `edit/plan.py`.
- **Timing** (pauses between sentences, when a visual beat lands): edit `PAUSES` or the
  segment anchors in `edit/plan.py`.
- **Narration**: re-voice the section, replace its file in `audio/takes/`, and update its
  sentence times in `audio/alignment.json`.
- **Diagrams**: edit them in Lucid and export over the images in `visuals/`.

Then run `GENERATE.sh` again. For card-only changes with unchanged narration, timing,
and scene content, use `GENERATE.sh --reuse-clips` to rebuild both cuts and both
resolutions from the existing timed footage.

The title and closing formats follow slides 2 and 6 of the
[Demo Video Template](https://docs.google.com/presentation/d/11fAKrE-yiR9ql2FNkg_rNgE-Rkz0cqWRKjLSyo3zL1g/edit).
Their separate backgrounds retain the template artwork; text remains editable in code.
On Linux, set `CHROMIUM` to the browser executable and `PLAYWRIGHT_CORE` to the
installed module directory when they are not found automatically. NVIDIA Sans fonts
are also discovered under `/usr/share/fonts/truetype/nvidia`.
