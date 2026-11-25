#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Master edit plan for the demo video.

Every timing decision for the final cut lives here:
  * where each narration sentence lands (one take per section, plus extra pauses),
  * how each clip is time-warped so its beats land on the narration,
  * the crossfades between segments, the captions and the on-screen disclaimer.

From demo-video/:

    uv run --no-project --with numpy python -I edit/plan.py

It writes edit/plan.json (read by edit/captions.mjs and edit/assemble.py) and prints the
commands that render the warped clips into clips/timed/.
"""
import json
import re
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FPS = 30
XF = 0.5            # crossfade between segments
TITLE = 5.0         # title card length, including its crossfade into section 1
TITLE_XF = 0.6
END_HOLD = 3.4      # the end card stays this long after the last word,
FADE_OUT = 1.0      # fading to black over the last second
DISCLAIMER = "Simulated results, benchmark scenario. Your network, your results."

# Extra silence before a sentence (1-based), on top of the take's own pause.
PAUSES = {
    1: {2: 0.25, 3: 0.25, 4: 0.35, 5: 0.4},
    2: {3: 0.2, 4: 0.2, 5: 0.6, 6: 0.2, 7: 0.3, 8: 0.3},
    3: {4: 0.5, 5: 0.2, 6: 1.0, 7: 0.9},           # 6: room to cut to the Dashboard
    4: {2: 1.0, 3: 0.2, 4: 0.3, 5: 0.3, 6: 0.2, 7: 1.0},  # 2, 7: room to switch Dashboard tabs
    5: {2: 0.4, 3: 1.7},                            # 3: room to cut to the end card
}
# Segments in order. `lead` is the time from a section's first segment start to its first word;
# `hold` is the time after the segment's last word before the next segment starts crossfading in.
# Warp anchors map output time to scene (or Dashboard clip) time:
#   "start" / "end"     segment edges
#   "S3", "S3+0.5"      start of sentence 3 of the section's take, plus an offset
#   "E3"                end of sentence 3
#   12.6 (a number)     a time inside the section's take, for beats inside a sentence
SEGMENTS = [
    dict(id="title", kind="card"),
    dict(id="section-1", kind="scene", page="section1/index.html", section=1, sentences=(1, 5), lead=1.0, hold=1.2,
         anchors=[("start", 0.0), ("S1", 1.0), ("S2", 7.2), ("S3", 10.9), ("S4", 14.6), ("S5", 22.0),
                  ("end", 30.0)]),
    dict(id="section-2", kind="scene", page="section2/index.html", section=2, sentences=(1, 8), lead=0.9, hold=1.5,
         anchors=[("start", 0.0), ("S1", 0.3), ("S2", 6.9), ("S3", 13.2), ("S4", 18.1), ("S5", 23.8),
                  ("S6", 28.1), ("S7", 35.4), ("S8", 39.0), ("end", 48.6)]),
    # "...dispatches developer agents" (take 4.85 s) moves the spotlight to the developers.
    dict(id="section-3a", kind="scene", page="section3/index.html", section=3, sentences=(1, 5), lead=0.8, hold=0.4,
         anchors=[("start", 0.0), ("S1", 0.3), ("S2", 1.95), (4.85, 6.0), ("S3", 9.6), ("S4", 13.85),
                  ("S5", 16.3), ("end", 21.8)]),
    # Click the cuOpt card in the pause, fast-forward the developer's run during "iterate quickly",
    # land the evaluation result on "guidance," (22.63) and the judge's Success on "the goal" (23.78),
    # close the drawer as sentence 7 starts and open the leaderboard.
    dict(id="section-3b", kind="dashboard", clip="section3", section=3, sentences=(6, 7), hold=1.3,
         anchors=[("start", 0.0), ("S6-0.1", 1.25), ("S6+0.5", 2.5), ("S6+1.2", 3.5), ("S6+2.6", 8.0),
                  ("S6+3.2", 8.8), (22.63, 12.2), (23.78, 15.2), ("S7-0.65", 16.7), ("S7", 17.35),
                  ("S7+1.4", 19.45), ("end", 24.0)]),
    # The example solutions in the Dashboard. Lineage: the cursor reaches the first solution on
    # "example solutions" and runs down the chain on "each one building on the last" (S1+4.26). The
    # Leaderboard tab opens in the pause and each row lights up as its solution is described; the
    # cursor moves to the cost on "25 million", "cutting cost" (S4+3.705) and "Cost fell", and to the
    # fill rate on "and fill rate" (S6+1.869). The Metrics tab opens in the pause before the last
    # sentence, the RL row is hovered until "24% below the start" (S7+4.577), then the whole cost
    # curve shows.
    dict(id="section-4", kind="dashboard", clip="section4", section=4, sentences=(1, 7), lead=0.8, hold=1.6,
         anchors=[("start", 0.0), ("S1+2.5", 3.6), ("S1+3.4", 4.6), ("S1+4.26", 5.1), ("E1-0.1", 6.5),
                  ("S2-0.6", 7.35), ("S2+0.35", 8.6), ("S3", 13.6), ("S3+0.7", 14.3), ("S4-0.1", 16.6),
                  ("S4+0.5", 17.2), ("S4+3.705", 20.0), ("S4+4.205", 20.6), ("S5-0.1", 22.7),
                  ("S5+0.5", 23.3), ("S6", 29.9), ("S6+0.5", 30.4), ("S6+1.869", 31.7), ("S6+2.419", 32.3),
                  ("E6+0.1", 34.5), ("S7-0.55", 35.25), ("S7+0.3", 36.2), ("S7+4.577", 40.6),
                  ("end", 44.5)]),
    # Drafts appear on "branch out", runs start on "the manager runs and supervises", the lineage
    # opens as the disclaimer sentence starts, and the drawer shows the manager's branch message.
    dict(id="section-5", kind="dashboard", clip="section5", section=5, sentences=(1, 2), lead=0.9, hold=1.2,
         anchors=[("start", 0.0), ("S1+0.4", 0.6), ("S1+2.6", 2.7), ("S1+3.5", 5.0), ("S1+5.3", 7.4),
                  ("S1+6.0", 9.4), ("S1+6.5", 10.2), ("S2-0.2", 11.6), ("S2+0.3", 12.3), ("S2+3.0", 16.3),
                  ("S2+3.8", 17.3), ("end", 20.6)]),
    dict(id="end", kind="card", section=5, sentences=(3, 4)),
]

# Captions per section and sentence. Numbers are written as numerals; NUMBERS gives the spoken
# words so chunk timing can count syllables.
CAPTIONS = {
    1: [
        ["Every day, a supply chain has to decide", "how much to order, and where to send it."],
        ["Order too little, and shelves go empty."],
        ["Order too much, and cash sits in a warehouse."],
        ["Demand and lead times are uncertain,", "and standard reordering rules break down when conditions shift."],
        ["Supply chains need policies that stay robust", "when the future doesn't match the forecast."],
    ],
    2: [
        ["The Inventory Simulation and Optimization blueprint", "includes a simulator built for exactly this problem."],
        ["It models a multi-echelon, multi-SKU supply chain:", "factories, distribution centers, and stores."],
        ["You describe your network, products, demand,", "lead times, and costs."],
        ["A decision-making policy places orders every simulated day,", "and the simulator responds."],
        ["Forecasts will be wrong, so we don't rely on them."],
        ["Instead, we randomly simulate many potential futures:", "demand spikes, late shipments, quiet seasons, and more."],
        ["Every policy is judged across all of them."],
        ["That makes the simulator a safe place to test and train new ideas,", "and to validate them with evidence",
         "before anything touches a real warehouse."],
    ],
    3: [
        ["Now add agents."],
        ["A manager agent takes your goal and dispatches developer agents,", "and each one builds a candidate policy."],
        ["But how do you know a policy is any good?"],
        ["You need a deterministic verifier."],
        ["In the simulator, the verifier scores every candidate", "the same way, every time."],
        ["Because the check is repeatable,", "agents can iterate quickly with minimal human guidance,",
         "and you know when the goal has been met."],
        ["This is agentic algorithm discovery", "and can be applied well beyond inventory management."],
    ],
    4: [
        ["The blueprint comes with an example supply chain",
         "and a few example solutions, each one building on the last."],
        ["The first is a safety stock policy", "that reorders whenever inventory falls below a set level."],
        ["It costs about 25 million a year in simulation,", "counting holding stock, placing orders, shipping,",
         "and a penalty for every lost sale."],
        ["An agent tuned those reorder levels", "for each echelon and product class, cutting cost 12%."],
        ["The next used NVIDIA cuOpt to solve a daily linear program",
         "that coordinates shipments and shared capacity across the network."],
        ["Cost fell to about 19 million,", "and fill rate rose from 85% to 96%."],
        ["A reinforcement learning policy refined that further,", "to about 18.6 million, 24% below the start."],
    ],
    5: [
        ["Agents can also branch out from the best result so far,",
         "and the manager runs and supervises many experiments at once."],
        ["These results come from a benchmark scenario,", "and your own network will give different results."],
        ["You can run the blueprint on your own supply chain."],
        ["It's available on GitHub."],
    ],
}
# Callouts for the callout cut (final/demo-video-callouts-*.mp4): the template's video overlay, a
# white box over a green bar, emphasizing key details. They go over full-screen footage only (the
# slide sections already carry talking points, and a white box would sit on their white panel).
# (section, from, to, text); "S3+0.3" is 0.3 s after sentence 3 starts, "E3" when it ends.
CALLOUTS = [
    (1, "S5+0.3", "E5+0.3", "Goal: policies that hold up when forecasts miss"),
    (3, "S7+1.6", "E7+0.3", "Agentic algorithm discovery"),          # once the leaderboard has scrolled
    (4, "S1+0.3", "E1+0.2", "Example network: 10 locations, 2,000 SKUs"),
    (4, "S3+0.3", "E3+0.2", "Total cost: holding · orders · shipping · lost sales"),
    (4, "S4+0.3", "E4+0.2", "Tuned reorder points: \u221212% total cost"),
    (4, "S6+0.2", "E6+0.3", "NVIDIA cuOpt daily LP: \u221221% cost, 96% fill rate"),
    (4, "S7+0.3", "E7+0.3", "Reinforcement learning: \u221224% total cost"),
    (5, "S1+0.3", "E1+0.3", "Branch from the best · run many in parallel"),
]
CALLOUT_SEGMENTS = {"section-1", "section-3b", "section-4", "section-5"}   # full-screen footage

NUMBERS = {"25": "twenty five", "12%": "twelve percent", "19": "nineteen", "85%": "eighty five",
           "96%": "ninety six percent", "18.6": "eighteen point six", "24%": "twenty four percent"}


def frame(t):
    return round(t * FPS) / FPS


def envelope(path):
    """10 ms RMS envelope in dBFS."""
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", "16000", "-"],
                         capture_output=True, check=True).stdout
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768
    n = len(x) // 160
    rms = np.sqrt(np.mean(x[: n * 160].reshape(n, 160) ** 2, axis=1))
    return 20 * np.log10(rms + 1e-9), len(x) / 16000


def dips(db, a, b, floor=-42.0, min_len=0.05):
    """Quiet stretches (start, end) between take times a and b."""
    out, i, hi = [], int(a * 100), min(int(b * 100), len(db))
    while i < hi:
        if db[i] < floor:
            j = i
            while j < hi and db[j] < floor:
                j += 1
            if (j - i) / 100 >= min_len:
                out.append((i / 100, j / 100))
            i = j
        else:
            i += 1
    return out


def syllables(text):
    for k, v in NUMBERS.items():
        text = text.replace(k, v)
    n = 0
    for w in re.findall(r"[a-z']+", text.lower()):
        c = len(re.findall(r"[aeiouy]+", w))
        if w.endswith("e") and not w.endswith(("le", "ee")) and c > 1:
            c -= 1
        n += max(1, c)
    return n


# ------------------------------------------------------------------------------ takes
ALIGN = json.loads((ROOT / "audio" / "alignment.json").read_text())


def load_take(entry):
    """One alignment entry: its sentences, envelope, and cut points between sentences."""
    a = ALIGN[entry]
    path = ROOT / "audio" / "takes" / a["path"]
    db, dur = envelope(path)
    loud = np.nonzero(db > -42)[0]
    last = (loud[-1] + 1) / 100
    sents = [[s["start"], s["end"]] for s in a["sentences"]]
    sents[-1][1] = float(min(sents[-1][1], last + 0.05))
    # Cut between sentences at the quietest 10 ms in the middle of each pause.
    cuts = [0.0]
    for (s0, e0), (s1, _) in zip(sents, sents[1:]):
        lo, hi = int((e0 + 0.2 * (s1 - e0)) * 100), int((s1 - 0.2 * (s1 - e0)) * 100)
        cuts.append((lo + int(np.argmin(db[lo:hi + 1])) + 0.5) / 100)
    cuts.append(dur)
    return dict(path=str(path.relative_to(ROOT)), duration=dur, sentences=sents, cuts=cuts, db=db)


# Each section is its take, sentence by sentence ("pieces"). Pauses between sentences keep the
# take's own gaps.
TAKES = {}
for sec in range(1, 6):
    base = load_take(str(sec))
    pieces = []
    for j, (s, e) in enumerate(base["sentences"]):
        pieces.append(dict(path=base["path"], start=s, end=e, cut0=base["cuts"][j], cut1=base["cuts"][j + 1],
                           db=base["db"]))
    gaps = [s1 - e0 for (_, e0), (s1, _) in zip(base["sentences"], base["sentences"][1:])]
    TAKES[sec] = dict(base, pieces=pieces, gaps=gaps)


def sentence_times(sec, first):
    """Absolute start and end of every sentence of a section, given where sentence 1 starts."""
    P, G = TAKES[sec]["pieces"], TAKES[sec]["gaps"]
    starts, ends = [], []
    for j, p in enumerate(P):
        starts.append(first if j == 0 else ends[-1] + G[j - 1] + PAUSES[sec].get(j + 1, 0.0))
        ends.append(starts[-1] + p["end"] - p["start"])
    return starts, ends


# ----------------------------------------------------------------------------- layout
ABS = {}
segments = [dict(id="title", kind="card", start=0.0, end=TITLE, duration=TITLE)]
cursor = TITLE - TITLE_XF
for spec in SEGMENTS[1:]:
    sec, (a, b) = spec["section"], spec["sentences"]
    start = frame(cursor)
    if sec not in ABS:
        ABS[sec] = sentence_times(sec, start + spec["lead"])
    starts, ends = ABS[sec]
    lead = starts[a - 1] - start
    assert lead >= XF + 0.25, f"{spec['id']}: only {lead:.2f}s before the first word"
    if spec["id"] == "end":
        end = frame(ends[b - 1] + END_HOLD)
    else:
        cursor = ends[b - 1] + spec["hold"]
        end = frame(cursor) + XF
    seg = dict(spec, start=start, end=end, duration=round(end - start, 4))
    seg.pop("anchors", None)

    def resolve(key, sec=sec, start=start, dur=seg["duration"]):
        if key == "start":
            return 0.0
        if key == "end":
            return dur
        if isinstance(key, (int, float)):
            S = TAKES[sec]["sentences"]
            j = max(i for i, (s, _) in enumerate(S) if s <= key + 1e-9)
            return ABS[sec][0][j] + (key - S[j][0]) - start
        m = re.fullmatch(r"([SE])(\d+)([+-]\d+(?:\.\d+)?)?", key)
        base = ABS[sec][0 if m.group(1) == "S" else 1][int(m.group(2)) - 1]
        return base + float(m.group(3) or 0) - start

    if "anchors" in spec:
        warp = [(round(resolve(k), 4), v) for k, v in spec["anchors"]]
        for (o0, s0), (o1, s1) in zip(warp, warp[1:]):
            assert o1 > o0 and s1 > s0, f"{spec['id']}: anchors out of order near {o0:.2f}"
        seg["warp"] = warp
        seg["slopes"] = [round((s1 - s0) / (o1 - o0), 2) for (o0, s0), (o1, s1) in zip(warp, warp[1:])]
        seg["out"] = f"clips/timed/{spec['id']}.mp4"
    segments.append(seg)

TOTAL = segments[-1]["end"]

# ------------------------------------------------------------------------------ audio
audio = []
for sec, take in TAKES.items():
    for j, p in enumerate(take["pieces"]):
        audio.append(dict(file=p["path"], src_start=p["cut0"], src_end=p["cut1"],
                          at=round(ABS[sec][0][j] - (p["start"] - p["cut0"]), 4)))

# --------------------------------------------------------------------------- captions
captions = []
for sec, sentences in CAPTIONS.items():
    take, (starts, ends) = TAKES[sec], ABS[sec]
    assert len(sentences) == len(take["pieces"]), f"section {sec}: caption sentences"
    for j, chunks in enumerate(sentences):
        p = take["pieces"][j]
        s, e = p["start"], p["end"]
        syl = [syllables(c) for c in chunks]
        bounds = [s]
        for i in range(1, len(chunks)):
            est = s + (e - s) * sum(syl[:i]) / sum(syl)
            punct = chunks[i - 1].rstrip()[-1] in ",:;"
            near = [d for d in dips(p["db"], s, e) if abs(d[1] - est) <= (0.6 if punct else 0.35)
                    and (punct or d[1] - d[0] >= 0.08)]
            bounds.append(max(near, key=lambda d: d[1] - d[0])[1] if near else est)
        for i, text in enumerate(chunks):
            t0 = starts[j] + (bounds[i] - s) - 0.05
            t1 = starts[j] + (bounds[i + 1] - s) - 0.05 if i + 1 < len(chunks) else ends[j] + 0.35
            captions.append(dict(start=round(t0, 3), end=round(t1, 3), text=text, section=sec, sentence=j + 1))
captions.sort(key=lambda c: c["start"])
for cur, nxt in zip(captions, captions[1:]):
    if nxt["start"] - cur["end"] < 0.6:     # no blank flashes between sentences
        cur["end"] = nxt["start"]
    assert cur["end"] <= nxt["start"] + 1e-6

# On-screen disclaimer while the Dashboard (with its metrics) is fully on screen, kept up across
# the crossfade between back-to-back Dashboard segments.
disclaimer = []
for s in segments:
    if s["kind"] != "dashboard":
        continue
    span = dict(start=round(s["start"] + XF, 3), end=round(s["end"] - XF, 3))
    if disclaimer and span["start"] - disclaimer[-1]["end"] < 1.0:
        disclaimer[-1]["end"] = span["end"]
    else:
        disclaimer.append(span)

# Callouts: absolute times from sentence anchors; each must sit inside one full-screen segment,
# clear of its crossfades, and must not overlap the next.
def sentence_time(sec, key):
    m = re.fullmatch(r"([SE])(\d+)([+-]\d+(?:\.\d+)?)?", key)
    return ABS[sec][0 if m.group(1) == "S" else 1][int(m.group(2)) - 1] + float(m.group(3) or 0)


callouts = []
for sec, a, b, text in CALLOUTS:
    t0, t1 = round(sentence_time(sec, a), 3), round(sentence_time(sec, b), 3)
    host = [g for g in segments if g["start"] + XF <= t0 and t1 <= g["end"] - XF]
    assert host and host[0]["id"] in CALLOUT_SEGMENTS, f"callout {text!r} is not over full-screen footage"
    callouts.append(dict(start=t0, end=t1, text=text, segment=host[0]["id"]))
for cur, nxt in zip(callouts, callouts[1:]):
    assert cur["end"] + 0.3 <= nxt["start"], f"callouts overlap: {cur['text']!r}"

end_seg = segments[-1]
plan = dict(
    fps=FPS, xf=XF, title_xf=TITLE_XF, duration=TOTAL, fade_out=FADE_OUT, disclaimer_text=DISCLAIMER,
    segments=segments, audio=audio, captions=captions, disclaimer=disclaimer, callouts=callouts,
    # The end card's URL line fades in just before "It's available on GitHub."
    end_card=dict(url_in=round(ABS[5][0][3] - 0.3 - end_seg["start"], 3)),
    sentences={sec: [dict(start=round(s, 3), end=round(e, 3)) for s, e in zip(*ABS[sec])] for sec in ABS},
)
(ROOT / "edit" / "plan.json").write_text(json.dumps(plan, indent=1))

# ----------------------------------------------------------------------------- report
print(f"total {TOTAL:.2f}s ({int(TOTAL // 60)}:{TOTAL % 60:05.2f})")
for s in segments:
    extra = f" slopes {s['slopes']}" if "slopes" in s else ""
    print(f"  {s['id']:10} {s['start']:7.2f} -> {s['end']:7.2f} ({s['duration']:6.2f}s){extra}")
commands = []
for s in segments:
    if "warp" not in s:
        continue
    warp = ",".join(f"{o:.3f}:{v:.3f}" for o, v in s["warp"])
    if s["kind"] == "scene":
        commands.append(f"node animation/render.mjs --page animation/{s['page']} --warp {warp} "
                        f"--duration {s['duration']} --out {s['out']}")
    else:
        commands.append(f"node animation/dashboard/record.mjs --clip {s['clip']} --warp {warp} "
                        f"--duration {s['duration']} --out {s['out']}")
script = ROOT / "edit" / "render_clips.sh"
script.write_text("#!/bin/sh\n"
                  "# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
                  "# SPDX-License-Identifier: Apache-2.0\n\n"
                  "# Written by edit/plan.py: renders every warped clip in parallel. Run from demo-video/.\n"
                  "set -e\ncd \"$(dirname \"$0\")/..\"\nmkdir -p clips/timed/logs\npids=\"\"\n"
                  + "".join(f"{c} > clips/timed/logs/{s} 2>&1 &\npids=\"$pids $!\"\n" for c, s in
                            zip(commands, [f"{x['id']}.log" for x in segments if "warp" in x]))
                  + "# Wait for each render and stop if any of them failed.\n"
                  "for pid in $pids; do\n"
                  "  wait \"$pid\" || { echo \"a clip failed to render; see clips/timed/logs/\" >&2; exit 1; }\n"
                  "done\n")
script.chmod(0o755)
print(f"\nwrote {script.relative_to(ROOT)}:")
print("\n".join(commands))
