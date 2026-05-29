---
name: candidate-mechanism-reviewer
description: Review a discovery candidate for semantic equivalence between the selected idea, task packet, metadata, source code, review record, and evaluator handoff. Use before evaluating or promoting Deep Agents-authored candidates.
---

# Candidate Mechanism Reviewer

Read and follow `docs/agent_governance.md` before using this skill.

## Purpose

Reject candidates that satisfy the Python API while implementing a different
mechanism than the selected idea. This skill specifically catches failures such
as a GNN hypothesis becoming `action_scale_probe` metadata or a neural idea
returning a constant zero tensor.

## Required Inputs

Read the smallest artifact set that proves the chain:

- idea record from `ideas/`
- selector decision from `selector/`
- task packet from `task_packets/`
- prompt from `prompts/`
- candidate source and `candidate_metadata.json`
- Candidate-harness run/output summary when present
- review record when present
- score/candidate record when present

## Review Procedure

1. Verify representation preservation:
   `idea.novelty_diversity_tag -> task_packet.candidate_metadata_template ->
   candidate_metadata.json -> CANDIDATE_METADATA -> candidate_record`.

2. Verify implementation mechanism:
   - smoke labels use only smoke mechanisms
   - neural labels use `candidate_harness`, `trainable_module`, or
     `trained_checkpoint`
   - trainable/checkpoint candidates cite the required training/checkpoint
     evidence

3. Verify observation use:
   - neural candidates must read observation values in `act()`
   - shape/device-only use is not enough
   - constant zero/order-scale policies are smoke unless explicitly labeled as
     smoke ablations

4. Verify action semantics:
   - `simulator_action` returns nonnegative shipment quantities
   - `raw_representation` returns finite raw logits/features and lets the
     evaluator decode nonnegativity
   - final shape is compatible with `(B, |F|)` after evaluator decoding

5. Verify MDP boundaries:
   - no candidate-owned transition, feasibility, cost, reward, KPI, seed,
     graph, demand, lead-time, or baseline semantics
   - no hidden promotion seed or hidden stress artifact access

## Required Finding Format

For every finding include:

- artifact path
- exact field or source construct
- expected contract
- observed behavior
- decision: reject, block for human review, or accept

Do not accept a candidate with representation or mechanism drift because it
"runs." A runnable wrong mechanism is failed discovery evidence.
