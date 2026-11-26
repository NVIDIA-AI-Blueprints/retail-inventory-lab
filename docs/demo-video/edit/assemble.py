#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Assembles the final cut from edit/plan.json.

From demo-video/, after edit/plan.py, edit/render_clips.sh and edit/captions.mjs:

    python3 edit/assemble.py              # everything
    python3 edit/assemble.py cards audio  # only some steps: cards, audio, video, callouts, small

  cards     title and end card segments built from the slide layers (clips/timed/title.mp4, end.mp4)
  audio     every narration sentence placed on the timeline, then loudness-normalized to -16 LUFS
            (audio/narration.wav)
  video     the main cut: segments joined with crossfades, captions and the disclaimer overlaid,
            muxed with the narration (final/demo-video-4k.mp4)
  callouts  the callout cut: the same, without captions, with the callouts from edit/plan.py
            (final/demo-video-callouts-4k.mp4)
  small     1080p copies of both cuts for sharing (final/*-1080p.mp4)
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLAN = json.loads((ROOT / "edit" / "plan.json").read_text())
FPS = PLAN["fps"]
TOTAL = PLAN["duration"]
SEGS = PLAN["segments"]
CAPS = ROOT / "edit" / "out" / "captions"
X264 = ["-c:v", "libx264", "-preset", "slow", "-crf", "14", "-pix_fmt", "yuv420p", "-r", str(FPS),
        "-movflags", "+faststart"]


def ffmpeg(*args):
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *map(str, args)]
    subprocess.run(cmd, check=True, cwd=ROOT)


def seg(seg_id):
    return next(s for s in SEGS if s["id"] == seg_id)


def cards():
    layers = "slides/layers"
    title = seg("title")["duration"]
    # Title: fade up from black, the title text half a beat later.
    ffmpeg("-loop", 1, "-framerate", FPS, "-t", title, "-i", f"{layers}/title-base.png",
           "-loop", 1, "-framerate", FPS, "-t", title, "-i", f"{layers}/title-text.png",
           "-filter_complex",
           "[1:v]format=rgba,fade=t=in:st=0.35:d=0.8:alpha=1[t];[0:v]format=rgba[b];"
           "[b][t]overlay=format=auto,fade=t=in:st=0:d=0.5,format=yuv420p[v]",
           "-map", "[v]", *X264, "clips/timed/title.mp4")
    # End card: same title, the GitHub URL (rows below y=1700 of the text layer) fades in on
    # "It's available on GitHub", then the card fades to black.
    end = seg("end")["duration"]
    url_in = PLAN["end_card"]["url_in"]
    ffmpeg("-loop", 1, "-framerate", FPS, "-t", end, "-i", f"{layers}/title-base.png",
           "-loop", 1, "-framerate", FPS, "-t", end, "-i", f"{layers}/end-card-text.png",
           "-filter_complex",
           "[1:v]format=rgba,split[a][b];[a]crop=3840:1700:0:0[title];"
           f"[b]crop=3840:460:0:1700,fade=t=in:st={url_in}:d=0.5:alpha=1[url];[0:v]format=rgba[bg];"
           "[bg][title]overlay=0:0[x];[x][url]overlay=0:1700,"
           f"fade=t=out:st={end - PLAN['fade_out']:.3f}:d={PLAN['fade_out']},format=yuv420p[v]",
           "-map", "[v]", *X264, "clips/timed/end.mp4")
    print("cards: clips/timed/title.mp4, clips/timed/end.mp4")


def audio():
    files = sorted({p["file"] for p in PLAN["audio"]})
    inputs = sum((["-i", f] for f in files), [])
    chains, labels = [], []
    for i, p in enumerate(PLAN["audio"]):
        k = files.index(p["file"])
        d = p["src_end"] - p["src_start"]
        delay = round(p["at"] * 44100)
        chains.append(f"[{k}:a]atrim=start={p['src_start']}:end={p['src_end']},asetpts=PTS-STARTPTS,"
                      f"afade=t=in:d=0.01,afade=t=out:st={d - 0.01:.4f}:d=0.01,"
                      f"adelay=delays={delay}S:all=1[p{i}]")
        labels.append(f"[p{i}]")
    graph = ";".join(chains) + ";" + "".join(labels) + (
        f"amix=inputs={len(labels)}:normalize=0:duration=longest,aresample=48000,"
        f"apad=whole_dur={TOTAL},atrim=end={TOTAL}[a]")
    ffmpeg(*inputs, "-filter_complex", graph, "-map", "[a]", "-c:a", "pcm_f32le", "edit/out/narration-raw.wav")
    # Two-pass loudness normalization to -16 LUFS integrated, -1.5 dBTP.
    target = "I=-16:TP=-1.5:LRA=11"
    out = subprocess.run(["ffmpeg", "-hide_banner", "-i", "edit/out/narration-raw.wav", "-af",
                          f"loudnorm={target}:print_format=json", "-f", "null", "-"],
                         cwd=ROOT, capture_output=True, text=True, check=True).stderr
    m = json.loads(re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", out).group(0))
    ffmpeg("-i", "edit/out/narration-raw.wav", "-af",
           f"loudnorm={target}:measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
           f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:"
           f"offset={m['target_offset']}:linear=true,aresample=48000",
           "-c:a", "pcm_s24le", "audio/narration.wav")
    print(f"audio: audio/narration.wav (input {m['input_i']} LUFS, {m['input_tp']} dBTP)")


CALLOUTS = ROOT / "edit" / "out" / "callouts"
CUTS = {
    # The main cut: burned-in captions and the disclaimer.
    "main": dict(name="demo-video", captions=True, callouts=False),
    # The callout cut: no captions; key details in the template's white-box overlay.
    "callouts": dict(name="demo-video-callouts", captions=False, callouts=True),
}


def build(cut):
    """Join the segments with crossfades, add this cut's overlays, and mux the narration."""
    spec = CUTS[cut]
    order = [s["id"] for s in SEGS]
    inputs = sum((["-i", f"clips/timed/{i}.mp4"] for i in order), [])
    n = len(order)
    layers = []                      # (input index, filter chain producing an rgba layer, y position)
    if spec["captions"]:
        inputs += ["-f", "concat", "-i", str(CAPS / "captions.ffconcat")]
        layers.append((n, "format=rgba", "1760"))
    for d in PLAN["disclaimer"]:
        length = d["end"] - d["start"]
        inputs += ["-loop", "1", "-framerate", str(FPS), "-t", f"{length:.4f}", "-i", str(CAPS / "disclaimer.png")]
        layers.append((n + len(layers), f"format=rgba,fade=t=in:st=0:d=0.35:alpha=1,"
                       f"fade=t=out:st={length - 0.35:.4f}:d=0.35:alpha=1,setpts=PTS+{d['start']:.4f}/TB", "1760"))
    if spec["callouts"]:
        for k, c in enumerate(PLAN["callouts"]):
            length = c["end"] - c["start"]
            inputs += ["-loop", "1", "-framerate", str(FPS), "-t", f"{length:.4f}",
                       "-i", str(CALLOUTS / f"callout-{k:02d}.png")]
            # Fade in while rising 28 px into place, then fade out.
            layers.append((n + len(layers), f"format=rgba,fade=t=in:st=0:d=0.35:alpha=1,"
                           f"fade=t=out:st={length - 0.35:.4f}:d=0.35:alpha=1,setpts=PTS+{c['start']:.4f}/TB",
                           f"'1580+28*pow(max(0,1-(t-{c['start']:.4f})/0.45),2)'"))
    inputs += ["-i", "audio/narration.wav"]
    audio_in = n + len(layers)

    g = [f"[{i}:v]fps={FPS},settb=1/{FPS},format=yuv420p[v{i}]" for i in range(n)]
    prev = "v0"
    for i in range(1, n):
        dur = PLAN["title_xf"] if i == 1 else PLAN["xf"]
        g.append(f"[{prev}][v{i}]xfade=transition=fade:duration={dur}:offset={SEGS[i]['start']:.4f}[x{i}]")
        prev = f"x{i}"
    for k, (index, chain, y) in enumerate(layers):
        g.append(f"[{index}:v]{chain}[l{k}];[{prev}][l{k}]overlay=x=0:y={y}:eval=frame:eof_action=pass[o{k}]")
        prev = f"o{k}"
    g.append(f"[{prev}]format=yuv420p[v]")
    out = f"final/{spec['name']}-4k.mp4"
    Path(ROOT / "final").mkdir(exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-stats", *inputs,
                    "-filter_complex", ";".join(g), "-map", "[v]", "-map", f"{audio_in}:a",
                    "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
                    "-r", str(FPS), "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                    "-t", f"{TOTAL:.4f}", "-movflags", "+faststart", out],
                   check=True, cwd=ROOT)
    print(f"{cut}: {out}")


def video():
    build("main")


def callouts():
    build("callouts")


def small():
    for spec in CUTS.values():
        name = spec["name"]
        ffmpeg("-i", f"final/{name}-4k.mp4", "-vf", "scale=1920:1080:flags=lanczos",
               "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
               "-c:a", "copy", "-movflags", "+faststart", f"final/{name}-1080p.mp4")
        print(f"small: final/{name}-1080p.mp4")


STEPS = dict(cards=cards, audio=audio, video=video, callouts=callouts, small=small)
for name in sys.argv[1:] or STEPS:
    STEPS[name]()
