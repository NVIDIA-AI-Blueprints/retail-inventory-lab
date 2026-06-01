---
name: discovery-evidence-curator
description: Refresh and inspect discovery candidate evidence after a batch so subsequent Deep Agents planning sees elites, near misses, repeated failures, diversity gaps, and KPI decomposition instead of stale or empty context.
---

# Discovery Evidence Curator

## Purpose

Make the next planning turn evidence-backed. Use after `discover-run`,
`discover-evaluate`, or `discover-analyze`, and before asking Deep Agents to select or
implement more candidates.

## Read First

- `docs/agent_governance.md`
- `docs/discovery_operations.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`

## Required Artifacts

Inspect, when present:

- `candidate_store.json`
- `journal.jsonl`
- `search_controller.json`
- `run_summary.json`
- `throughput_summary.json`
- `candidate_evidence/candidate_evidence_pack.json`
- `context/context_pack.json`
- `analysis_evidence/analysis_evidence_pack.json`
- per-candidate `score.json`, `candidate_record.json`, and gate artifacts

## Curation Checklist

Before the next planning call, verify:

- candidate evidence is non-empty when evaluated candidates exist
- sections include elites, near misses, diverse alternatives, failures, and
  recent attempts where available
- repeated constant, zero, or smoke-only attempts are summarized as a failure
  mode
- each included item cites source score and candidate-record hashes
- search and validation seed evidence is candidate-visible
- promotion seed IDs, hidden stress paths, and per-seed promotion traces are
  absent
- budget reports explain included and omitted counts
- Agent traces cite the current context/evidence pack hash

## Stop Conditions

Stop and fix the producer contract if:

- a run with evaluated candidates produces empty candidate evidence
- context packs cite stale candidate stores or missing hashes
- hidden promotion material appears in planning or analysis context
- run summaries expected by the workflow controller are missing after a completed
  runner invocation
- evidence says a neural idea was evaluated but the candidate record is smoke
  or observation-independent
