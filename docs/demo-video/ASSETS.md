# Demo video assets

Everything needed to re-render the clips is in this folder. Lucid is only needed to change
diagram content; slide text is edited in `slides/build_text.mjs`.

## Re-rendering

From `demo-video/animation/`:

```bash
node render.mjs --page section1/index.html --out ../clips/section-1.mp4
node render.mjs --page section2/index.html --out ../clips/section-2.mp4
node render.mjs --page section3/index.html --out ../clips/section-3a.mp4
```

The Dashboard clips (sections 3, 4 and 5) have their own recorder. It serves the real Arena
Dashboard from `inventory-arena/` with a scripted fake backend; all beats are in the `CLIPS`
block of `animation/dashboard/timeline.mjs`. From `animation/dashboard/`:

```bash
node record.mjs --clip section3 --out ../../clips/section-3b.mp4
node record.mjs --clip section4 --out ../../clips/section-4.mp4
node record.mjs --clip section5 --out ../../clips/section-5.mp4
```

Section 4 loads the four example solutions from `examples/.arena`. Two Metrics-tab layout fixes
apply to the recording only, in `page-init.mjs`: the ranking column widths are fixed so the cost
values stay in view, and the y-axis title is hidden because it overlaps the tick labels.

Add `--stills 6,13.5 --scale 0.5` for quick previews. The Dashboard loads Web Awesome,
Tailwind, cytoscape and d3 from the jsDelivr CDN, so these two recordings need network access.

Add `--scale 1 --stills 4,9.5 --stills-dir <dir>` for review stills instead of a
video. Each scene keeps its timings in a `BEATS` block at the top of its
`scene.js`. The final cut leaves those alone and fits each clip to the voice-over
with `--warp` (both recorders take it; see [Final cut](#final-cut)). Open
`index.html?play` in a browser to preview in real time.

## Slides

The slide text is drawn in code: edit the strings in `TEXT` at the top of
`slides/build_text.mjs`, then run it from `demo-video/` and rebuild the video. Line breaks are
explicit, and the script warns when a section line runs past the text column. Text is NVIDIA
Sans, which must be installed.

```bash
node slides/build_text.mjs
```

| File | What it is |
|---|---|
| `slides/build_text.mjs` | Draws every text layer below from plain strings, in the original template's layout |
| `slides/layers/title-base.png` | Dark geometric background and top NVIDIA logo, no title text (template slide 2) |
| `slides/layers/end-base.png` | Green background and centered white NVIDIA logo, no URL (template slide 6) |
| `slides/layers/section2-base.png` | Slide 2 format: black background, white box, logo, no text (shared by sections 2 and 3) |
| `slides/layers/title-text.png`, `end-card-text.png` | Card text, transparent (written by `build_text.mjs`) |
| `slides/layers/sectionN-heading.png` | Section label and title, transparent (N = 2, 3; written by `build_text.mjs`) |
| `slides/layers/sectionN-bullet-1.png` to `-3.png` | Each talking point, transparent (written by `build_text.mjs`) |
| `slides/title-card-4k.png`, `slides/end-card-4k.png` | Title card and end card flattened, for previews (written by `build_text.mjs`) |

## Diagrams (from Lucid)

| File | What it is |
|---|---|
| `visuals/sim-stage-1.png` to `-5.png` | Simulator diagram build-up stages, all exported with one fixed frame so they line up (Lucid document "Demo video - simulator stages") |
| `visuals/lucid-simulator.png` | Full simulator diagram |
| `visuals/lucid-full-workflow.png` | Full agent workflow diagram, as in your Lucid page 1 |
| `visuals/lucid-simulator-dark.png`, `visuals/workflow-video-dark.png` | Dark-mode versions on a black background (Lucid pages "Simulator (dark)" and "Workflow (dark)"); exported with the same frames as the light versions. Not used in the cut |
| `visuals/workflow-video.png` | Video copy of the workflow diagram: stray box removed, "Evaluate Policy" relabeled "Verify Policy"; exported 1:1 with origin (-2190, -1030) so the spotlight coordinates in `animation/section3/index.html` line up (Lucid page "Workflow (video)") |

## Clips

| File | Section |
|---|---|
| `clips/section-1.mp4` | 1. The problem (code animation, `animation/section1`) |
| `clips/section-2.mp4` | 2. The simulator (slide layers and diagram stages, `animation/section2`) |
| `clips/section-3a.mp4` | 3, first half. Workflow diagram with spotlights (`animation/section3`) |
| `clips/section-3b.mp4` | 3, second half. Dashboard with the real experiments (`animation/dashboard`) |
| `clips/section-4.mp4` | 4. The example solutions in the Dashboard: Lineage, Leaderboard, Metrics (`animation/dashboard`) || `clips/section-5.mp4` | 5. Dashboard with many experiments (`animation/dashboard`) |
| `slides/end-card-4k.png` | 6. End card (a still) |

These are the clips at their designed pace. The final cut uses copies time-warped to the
voice-over, in `clips/timed/` (see below).

## Voice-over

| File | What it is |
|---|---|
| `audio/takes/section-1.mp3` to `section-5.mp3` | The ElevenLabs take used for each section: cloned voice "Myself", model eleven_v4, cuOpt spelled /ˈkuːɑːpt/ in IPA |
| `audio/alignment.json` | Sentence start and end times in each take. Section 2's second sentence was re-voiced (SKU written as "skew" so it is said that way) and spliced into `section-2.mp3`, keeping the original pauses. The section 3 boundary between "...every time." and "Because..." was corrected by hand: the automatic split took the comma in "the same way, every time" for the sentence break |
| `audio/narration.wav` | The finished narration track: every sentence placed on the video timeline, -16 LUFS, 48 kHz |

## Final cut

| File | What it is |
|---|---|
| `final/demo-video-4k.mp4` | The main cut: 3840x2160, 30 fps, 3:02, burned-in captions, AAC stereo |
| `final/demo-video-callouts-4k.mp4` | The callout cut: the same video without captions, with key details in the template's white-box overlay |
| `final/demo-video-1080p.mp4`, `final/demo-video-callouts-1080p.mp4` | 1080p copies for sharing |
| `final/demo-video.srt` | The same captions as a sidecar file |
| `edit/plan.py` | Every timing decision: pauses added between sentences, the warp that fits each clip to the narration, crossfades, caption chunks, the callouts (`CALLOUTS`), where the disclaimer shows |
| `edit/captions.mjs` | Renders the caption, disclaimer and callout overlays (NVIDIA Sans) and the SRT |
| `edit/assemble.py` | Builds the title and end cards, the narration track and the final videos |

To rebuild both cuts, run `GENERATE.sh` (about 15 minutes; the Dashboard needs network access
for its CDN libraries):

```bash
./GENERATE.sh
```

It runs five steps, each commented in the script: draw the slide text, plan the edit
(`plan.py` writes `edit/plan.json` and `edit/render_clips.sh`), render the six warped clips into
`clips/timed/` in parallel, draw the captions and callouts, and assemble both cuts. To move a beat,
change the anchors or pauses in `plan.py` and run it again. `assemble.py` also takes step names
(`cards`, `audio`, `video`, `callouts`, `small`) to redo just one.

The callouts only go over full-screen footage (sections 1, 3b, 4 and 5), and `plan.py` checks that
each sits inside one such segment, clear of crossfades. The Dashboard clips keep what the narration
points at above the callout box: the leaderboards scroll their rows up, the Lineage view is fitted
into the upper part of its panel, and the Metrics chart is shortened in `page-init.mjs`.

The card backgrounds were exported at 3840x2160 from slides 2 and 6 of the
[Demo Video Template](https://docs.google.com/presentation/d/11fAKrE-yiR9ql2FNkg_rNgE-Rkz0cqWRKjLSyo3zL1g/edit),
with only their editable text removed. The title uses centered white 200 pt medium text;
the closing card uses a centered white 75 pt URL beneath the logo. The URL layer fades
in at the narration anchor without cropping the text layer.

For card-only changes, `./GENERATE.sh --reuse-clips` skips scene recording and uses
the six existing `clips/timed/section-*.mp4` files. Use this only when narration,
timings, and scene content have not changed.
