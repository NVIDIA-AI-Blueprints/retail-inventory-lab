# Offline demo introduction

Open [`docs/demo-slideshow.html`](../../demo-slideshow.html) in Chrome, Edge,
Firefox, or Safari. Copy that single file to the presenter machine; it includes
all scene code and images and needs no webserver, internet connection, or audio.
The title slide waits for the presenter to advance.

The four slides cover the blueprint introduction, supply-chain uncertainty,
the simulator, and a handoff to the live Arena Dashboard. The two animations
reuse the scenes in `animation/section1` and `animation/section2`. Each animates to its first talking point on entry, then pauses. Click Next (or
press Right / Page Down) to animate to the next point and pause again. After the
last point, Next advances to the next slide. Clicking Next during a transition
finishes that transition immediately. Previous steps back through points.
Slide 3 compresses each transition to 0.6 seconds, skipping the original
video-paced waits between points. Slide 2 retains its original animation timing.
Named talking-point buttons seek to a relevant moment and pause there.

| Control | Action |
| --- | --- |
| Right / Page Down | Next point; next slide after the last point |
| Left / Page Up | Previous point; previous slide before the first point |
| Home / End | Introduction / live-demo handoff |
| Space | Pause or play to the next point |
| R | Replay from the start to the first point |
| Timeline | Seek and pause at a particular moment |
| N | Toggle presenter notes on the current screen |
| F | Enter or exit fullscreen, where the browser permits it |
| B | Blank the display and pause; press B or click to return |

Notes appear on the presentation screen, so hide them before presenting to an
audience. Animations restart to the first point when revisiting a slide. Play and Replay
also stop at talking points; they never run through the whole slide automatically. They do not advance while
the browser tab is hidden. The HTML works offline; the live Arena application
is separate and must be started and populated with the example experiments
beforehand. The last slide opens `http://localhost:57341` in a new tab; edit the
Arena address there if your Dashboard uses another host or port.

## Stage the slideshow on the presenter machine

Download [the standalone HTML from main](https://raw.githubusercontent.com/NVIDIA-AI-Blueprints/retail-inventory-lab/main/docs/demo-slideshow.html)
and save it as `demo-slideshow.html` in a local folder on the user's machine
(for example, `~/gtc-demo/`). Save the actual HTML file, rather than the GitHub
file-view page. Open that saved file in a browser and check both animations
before presenting. All assets are embedded; no adjacent files or webserver are
needed. The live Arena Dashboard must be installed and started separately.

## Rebuild

From the repository root, after editing the template or original animation assets:

```bash
uv run --no-project python docs/demo-video/slideshow/build.py
```

The builder uses only the Python standard library and writes
`docs/demo-slideshow.html`. It embeds the existing scene scripts and PNG assets
without changing the video sources or recorded benchmark artifacts. Change
slideshow controls, notes, and title/handoff content in `template.html`, then
rebuild. Browser fonts use local system fallbacks; no font download is required.

For a browser smoke check, copy the HTML alone to an empty directory, disable
network access, and open it using `file://`. Check both animations, image loads,
keyboard navigation, pause/replay/seek, final-frame hold, notes, fullscreen,
and the final link. The only network navigation should occur when explicitly
opening the live Dashboard.

## Validate point navigation

With Playwright Core and Chromium installed, rebuild and run the offline browser
regression check:

```bash
uv run --no-project python docs/demo-video/slideshow/build.py
PLAYWRIGHT_CORE=/path/to/playwright-core CHROMIUM=/path/to/chromium \
  node docs/demo-video/slideshow/test.mjs
```

The check copies only the HTML to a temporary directory, disables network access,
and verifies manual point progression and holds on both animated slides.
