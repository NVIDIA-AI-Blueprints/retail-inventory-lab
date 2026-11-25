# Demo Video Script

Target: about 3:00, 4K 30fps, calm and authoritative voice (cloned, ElevenLabs), burned-in captions.
Template: Google Slides "Demo Video Template" (S1 title card, S2 image + talking points, S4 full-bleed video + lower-third).

Final cut: [final/demo-video-4k.mp4](final/demo-video-4k.mp4) (3:02), a [1080p copy](final/demo-video-1080p.mp4), and [captions as SRT](final/demo-video.srt). A second cut, [final/demo-video-callouts-4k.mp4](final/demo-video-callouts-4k.mp4) ([1080p](final/demo-video-callouts-1080p.mp4)), drops the captions and calls out key details with the template's white-box overlay; the callouts are listed in `CALLOUTS` in `edit/plan.py`. Every timing is in `edit/plan.py`; see [ASSETS.md](ASSETS.md#final-cut) to rebuild.

## Structure

| # | Section | Budget | Final | Visual | Source |
|---|---------|--------|-------|--------|--------|
| 0 | Title card | ~5s | 0:00–0:05 | [Title card](slides/title-card-4k.png) | `slides/build_text.mjs` |
| 1 | [The problem](#1-the-problem-target-30s) | 30s | 0:04–0:29 | [Supply chain animation](clips/section-1.mp4) | Code animation in `animation/section1` |
| 2 | [The simulator](#2-the-simulator-target-60s) | 60s | 0:29–1:16 | [Simulator slide](clips/section-2.mp4) with the [simulator diagram](visuals/lucid-simulator.png) | Slide text (`slides/build_text.mjs`) + Lucid stages, `animation/section2` |
| 3 | [Agents and verifiers](#3-agents-and-verifiers-target-60s) | 60s | 1:15–1:50 | [Workflow slide](clips/section-3a.mp4) with the [workflow diagram](visuals/workflow-video.png) <br /> Then, [Dashboard clip](clips/section-3b.mp4) | Slide text (`slides/build_text.mjs`) + Lucid, `animation/section3`; Playwright, `animation/dashboard` |
| 4 | [Sample results](#4-sample-results-target-40s) | 40s | 1:50–2:40 | [Dashboard clip](clips/section-4.mp4) | Playwright, `animation/dashboard` |
| 5 | [Scale](#5-scale-target-20s) | 20s | 2:39–2:54 | [Dashboard clip](clips/section-5.mp4) | Playwright, `animation/dashboard` |
| 6 | End card | ~8s | 2:54–3:02 | [End card](slides/end-card-4k.png) | `slides/build_text.mjs` |

## Key topics and ideas

- Ordering decisions under uncertainty; supply chains need robust policies for deciding actions. The tradeoff: stockouts versus overstock
- Demand and lead times are uncertain and fixed reordering rules are brittle when conditions shift.
- The simulator is a safe experiment environment where agents can test and train new ideas before production.
- Agentic algorithm discovery combines coding agents with deterministic verifiers to push agent autonomy, trusted solutions, and rapid iterations.

## Pronunciations

| Word | Say it as |
|------|-----------|
| cuOpt | koo-opt |
| SKU | skew |
| SKUs | skews |

## Narration

### 1. The problem (target 30s)

Every day, a supply chain has to decide how much to order, and where to send it.
Order too little, and shelves go empty. Order too much, and cash sits in a warehouse.
Demand and lead times are uncertain, and standard reordering rules break down when conditions shift.
Supply chains need policies that stay robust when the future doesn't match the forecast.

### 2. The simulator (target 60s)

The Inventory Simulation and Optimization blueprint includes a simulator built for exactly this problem.
It models a multi-echelon, multi-SKU supply chain: factories, distribution centers, and stores.
You describe your network, products, demand, lead times, and costs. A decision-making policy places orders every simulated day, and the simulator responds.
Forecasts will be wrong, so we don't rely on them. Instead, we randomly simulate many potential futures: demand spikes, late shipments, quiet seasons, and more.
Every policy is judged across all of them.
That makes the simulator a safe place to test and train new ideas, and to validate them with evidence before anything touches a real warehouse.

### 3. Agents and verifiers (target 60s)

Now add agents. A manager agent takes your goal and dispatches developer agents, and each one builds a candidate policy.
But how do you know a policy is any good? You need a deterministic verifier.
In the simulator, the verifier scores every candidate the same way, every time.
Because the check is repeatable, agents can iterate quickly with minimal human guidance, and you know when the goal has been met.
This is agentic algorithm discovery and can be applied well beyond inventory management.

### 4. Sample Results (target 40s)

The blueprint comes with an example supply chain and a few example solutions, each one building on the last.
The first is a safety stock policy that reorders whenever inventory falls below a set level. It costs about twenty-five million a year in simulation, counting holding stock, placing orders, shipping, and a penalty for every lost sale.
An agent tuned those reorder levels for each echelon and product class, cutting cost twelve percent.
The next used NVIDIA cuOpt to solve a daily linear program that coordinates shipments and shared capacity across the network. Cost fell to about nineteen million, and fill rate rose from eighty-five to ninety-six percent.
A reinforcement learning policy refined that further, to about eighteen point six million, twenty-four percent below the start.

### 5. Scale (target 20s)

Agents can also branch out from the best result so far, and the manager runs and supervises many experiments at once.
These results come from a benchmark scenario, and your own network will give different results.
You can run the blueprint on your own supply chain. It's available on GitHub.

## Real numbers (Arena evaluation, scenario constrained_economic_sku_classes)

Source: `examples/.arena/experiments`. Costs are simulated currency units per year.

| Step | Experiment | Mean annual cost | vs. baseline | Fill rate |
|------|-----------|------------------|--------------|-----------|
| 0 | Baseline (s,S) | 24,621,101 | n/a | 85.0% |
| 1 | Tuned (s,S) thresholds | 21,626,292 | -12.2% | 85.0% |
| 2 | cuOpt multi-echelon | 19,394,927 | -21.2% | 96.5% |
| 3 | PPO refinement | 18,643,982 | -24.3% (about 5.98M) | 96.5% |
