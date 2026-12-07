# Tuned (s,S) thresholds — experiment plan

This plan authorizes repeating the full threshold search from scratch on the current hardware. It replaces the earlier
portable summary, whose original plan and raw screening records were not retained; their digests remain in
[provenance](../src/tuned-ss-thresholds/assets/provenance.json).

## Objective

Test whether twelve echelon/economic-class threshold parameters improve the native (s,S) baseline
([parent](baseline-ss-policy.md)) without changing its routing or feasibility semantics. Six `delta` reorder-point
offsets are bounded [-1, 2]; six `beta` lot-size multipliers are bounded [0.25, 4]. Preserve ceiling operations and
zero-demand behavior. The neutral policy (`delta` = 0, `beta` = 1) is the native baseline.

## Search

Follow the retained [protocol](../src/tuned-ss-thresholds/assets/protocol.json) for parameter order, normalization,
proposals, duplicates, and ranking:

- At most 96 unique candidates in three rounds of 32. Round 1 is the neutral policy plus the first 31 scrambled Sobol
  points; rounds 2 and 3 draw Gaussian proposals fitted to the best eight valid candidates so far.
- Screen every candidate on the same 128 trajectories (180 warmup and 365 measured days).
- Validate the neutral policy and the seven best distinct nonneutral screening candidates, eight policies in all, on the
  same 256 independent trajectories.
- Rank by mean native total cost, then higher fill rate, higher service level, and stable candidate ID. Freeze the
  validation winner before any final or diagnostic run.

## Seeds

Generate fresh screening, validation, and diagnostic seeds for this campaign. They must be disjoint from each other and
from the 1,000 reserved evaluation seeds in the private
[`evaluation/secrets/protocol.yaml`](../evaluation/secrets/protocol.yaml), which only the official Arena evaluation
uses. Check the disjointness before screening and record it.

## Evidence

Write the campaign's records to `runs/tuned-ss-thresholds/assets/`, which the project tracks:

- the seed manifest for every namespace, with its disjointness check;
- the trial log: every screening and validation trial with its candidate ID, parameters, rows, and KPIs;
- the complete eight-entry validation ranking and the frozen winner, recorded before the final evaluation;
- the SHA-256 digests of the search code, protocol, seed manifest, and trial log.

Publish the frozen winner at `runs/tuned-ss-thresholds/policy-bundle/` and update the
[experiment report](../src/tuned-ss-thresholds/README.md). Run a bounded smoke check and a fresh-process reload check
on the diagnostic seeds. Inventory Lab remains authoritative for scenario, transitions, feasibility, and KPIs.
