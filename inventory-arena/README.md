# Arena

**NOTICE AND DISCLAIMER:** This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

Arena is the agent orchestration component of the
[Inventory Simulation and Optimization Blueprint](../README.md). It coordinates
policy discovery through experiment services, a stage pipeline that runs
developer, evaluation, and read-only judge subagents, a Dashboard, and MCP
tools for the manager, the coding agent you use directly (such as Codex or
Claude Code). Arena launches separate developer and judge agents; official
evaluation runs a script without an AI agent.

- [Get started with Arena](../docs/arena/getting-started.md)
- [Run experiments](../docs/arena/experiments.md)
- [Operate Arena](../docs/arena/operations.md)
- [CLI and configuration reference](../docs/arena/reference.md)

For source development, see [Contributing](../CONTRIBUTING.md) and [AGENTS.md](AGENTS.md).
