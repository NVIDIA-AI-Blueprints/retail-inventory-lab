# Tuned (s,S) thresholds — retained experiment plan

This is a portable summary of the approved historical plan and material amendments. It is not a new authorization to repeat the full campaign. The original plan hash and code revision are retained in [provenance](../src/tuned-ss-thresholds/assets/provenance.json).

## Objective, protocol, and amendments

Test whether twelve echelon/economic-class threshold parameters improve the native baseline without changing its routing or feasibility semantics. Six `delta` offsets are bounded [-1,2]; six lot multipliers `beta` are bounded [0.25,4]. Preserve ceiling operations and zero-demand behavior.

The approved budget was at most 96 unique candidates in three rounds of 32, each screened on 128 trajectories. The first round used a neutral policy and Sobol proposals; later rounds used Gaussian proposals fitted to the best eight candidates. Independent 256-row validation compared the neutral policy and seven best nonneutral candidates. Rank by mean native cost, then higher fill, higher service, and stable candidate ID. Freeze the winner before the 1,000-row final evaluation and separate 32/eight-row reload diagnostics.

Historical screening/validation split alternate 32-row groups between GB300 and Ada; final evaluation used GB300 with 180 warmup and 365 measured days. The portable search re-evaluates the retained candidate list on explicit current-device protocols. It does not reconstruct adaptive proposal generation or claim identical historical selection on different hardware. Candidate-068 is the frozen historical selection.

## Current reproduction scope

Use the commands, prerequisites, and output paths in the [experiment report](../src/tuned-ss-thresholds/README.md). Run bounded compatibility checks first; write all new results to fresh directories under `runs/`. Full historical numbers remain evidence from the recorded revision and hardware, not promises about a current-device rerun. Inventory Lab remains authoritative for scenario, transitions, feasibility, and KPIs.
