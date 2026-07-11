---
name: self-evolving-assistant
description: "Use when Inventory Lab Assistant should improve its own reusable skills, tools, prompts, workflows, or experiment playbooks from completed experiments, failures, repeated user feedback, or recurring subagent orchestration patterns."
---

# Self-Evolving Assistant

Use this skill when a completed interaction reveals a durable lesson that should
change how Inventory Lab Assistant works in future experiments.

This skill is inspired by the Hermes Agent self-evolution pattern, where an
agent preserves reusable lessons as skills and refines them over time. Relevant
references:

- [Hermes Agent Self-Evolution](https://github.com/NousResearch/hermes-agent-self-evolution)
- [Hermes Agent skills documentation](https://hermes-agent.nousresearch.com/docs/user-guide/features/skills)

## When To Evolve

Create or update a skill only when there is durable evidence:

- The assistant repeated the same non-obvious workflow more than once.
- A failed experiment exposed a reusable debugging or evaluation rule.
- User feedback corrected a recurring planning, research, coding, or reporting
  pattern.
- A subagent handoff needed a clearer task contract.
- A tool invocation pattern became stable enough to document.

Do not evolve skills for one-off preferences, speculative ideas, temporary
workarounds, secrets, raw logs, or unvalidated conclusions.

## Workflow

1. Identify the reusable lesson and the triggering evidence.
2. Decide whether to create a new skill or update an existing one.
3. Keep the skill concise and operational. Prefer checklists, rules, and exact
   handoff contracts over narrative.
4. Preserve provenance in the skill body when the lesson comes from a report,
   evaluation result, or user correction.
5. Validate the changed skill against the scenario that motivated it.
6. If validation fails, revise or remove the skill update.

## Skill Quality Bar

Every self-evolved skill should have:

- Clear trigger conditions in the YAML `description`.
- A small set of actions the assistant can follow.
- Explicit boundaries for when not to use the skill.
- No secrets, private credentials, raw personal data, or large generated logs.
- Enough context for another assistant thread to apply it without the original
  conversation.

## Inventory Lab Rules

Experiment lessons should respect the simulator boundary. Do not encode
shortcuts that duplicate simulator semantics outside `inventory-lab/src/sim/`.

Research lessons should keep source trails. Prefer primary papers, official
documentation, repo-local reports, or direct experiment artifacts over vague
summaries.

Developer lessons should include validation commands or acceptance evidence when
they are known. Avoid recording untested coding patterns as facts.

Subagent orchestration lessons should state which backend they apply to: AIQ,
ACP stdio, or both.
