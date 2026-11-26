#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Builds the demo video from the sources in this folder:
#   final/demo-video-4k.mp4 (main cut, with captions), final/demo-video-callouts-4k.mp4 (callout
#   cut, no captions), a 1080p copy of each, and final/demo-video.srt
#
# Run it from anywhere:  docs/demo-video/GENERATE.sh
# Needs: node, uv, python3, ffmpeg, NVIDIA Sans, and network access for the Dashboard's
# web libraries. Takes about 15 minutes, most of it rendering clips and encoding.

set -euo pipefail
cd "$(dirname "$0")"

# 1. Draw the slide text (titles, headings, talking points) as image layers.
#    Edit the strings in slides/build_text.mjs to change any of that text.
echo "1/5 Drawing slide text"
node slides/build_text.mjs

# 2. Plan the edit: place each narration sentence on the timeline and work out how each
#    clip is time-warped to match it. Writes edit/plan.json and edit/render_clips.sh.
echo "2/5 Planning the edit"
uv run --no-project --with numpy python -I edit/plan.py

# 3. Render every clip, warped to the narration, into clips/timed/ (in parallel).
#    Per-clip logs go to clips/timed/logs/.
echo "3/5 Rendering clips"
sh edit/render_clips.sh

# 4. Draw the captions, the disclaimer and the callouts, and write the .srt file.
echo "4/5 Drawing captions and callouts"
node edit/captions.mjs

# 5. Build the title and end cards and the narration track, join everything into both
#    4K cuts, and make 1080p copies.
echo "5/5 Assembling the video"
python3 edit/assemble.py

echo "Done: final/demo-video-4k.mp4 and final/demo-video-callouts-4k.mp4"
