# Offline demo introduction

Open [`docs/demo-slideshow.html`](../../demo-slideshow.html) in Chrome, Edge,
Firefox, or Safari. Copy that single file to the presenter machine; it includes
all scene code and images and needs no webserver, internet connection, or audio.
The title slide waits for the presenter to advance.

The four slides cover the blueprint introduction, supply-chain uncertainty,
the simulator, and a handoff to the live Arena Dashboard. The two animations
reuse the scenes in `animation/section1` and `animation/section2`. Each plays
once on entry and holds its final frame; advancing slides is always manual.
Named talking-point buttons seek to a relevant moment and pause there.

| Control | Action |
| --- | --- |
| Right / Page Down | Next slide |
| Left / Page Up | Previous slide |
| Home / End | Introduction / live-demo handoff |
| Space | Pause or resume the current animation |
| R | Replay the current animation |
| Timeline | Seek and pause at a particular moment |
| N | Toggle presenter notes on the current screen |
| F | Enter or exit fullscreen, where the browser permits it |
| B | Blank the display and pause; press B or click to return |

Notes appear on the presentation screen, so hide them before presenting to an
audience. Animations restart when revisiting a slide. They do not advance while
the browser tab is hidden. The HTML works offline; the live Arena application
is separate and must be started and populated with the example experiments
beforehand. The last slide opens `http://localhost:57341` in a new tab; edit the
Arena address there if your Dashboard uses another host or port.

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
