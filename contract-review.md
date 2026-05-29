# Contract Review

The current discovery contract is Deep Agents-only for agent-authored work. The
contract ownership map is:

- Planning and analysis artifacts: Deep Agents workflow configs, runner tools,
  `AgentTraceRecord`, and schema validators.
- Candidate workspace boundary: `candidate_workspace_contract.py` and
  `DeepAgentsCandidateHarness`.
- Evaluation authority: simulator-owned evaluator gates, score records,
  candidate records, review records, runtime hot-path checks, and redaction
  scans.
- Promotion authority: final findings report, TS2 pass-through evidence,
  held-out promotion evidence when requested, and explicit human decisions.

Producer/consumer drift remains the main risk. Fix contract drift at the owning
source and update every producer and consumer together. Do not widen allowlists,
weaken validators, patch generated artifacts in place, or use runtime fallback
artifacts to make downstream commands pass.

The Deep Agents implementation has equivalent production coverage for:

- workflow config loading and model-profile routing
- bounded tool execution and trace records
- candidate-harness workspace setup, output validation, redaction, hashes, and
  review/evaluator handoff
- Researcher UI launch metadata and preflight checks
- operator smoke scripts and documentation guardrails
