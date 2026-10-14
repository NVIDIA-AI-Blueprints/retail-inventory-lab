# Configure Judge Models and Authentication

Arena launches each experiment review as a fresh ACP session through
`SubagentService`. By default, the judge reuses the configured
`subagents.developer` backend, model, and authentication. There is no separate
embedded model endpoint or mandatory judge API key.

The external manager connects through MCP and keeps its own model settings.
Selecting Codex or another manager in `project init` does not change Arena's
configured developer or judge backend.

## Select a Judge Backend

Open the active configuration:

```bash
inventory-arena edit config
```

Omit `judge.backend` to reuse the developer backend. To select a separate ACP
harness or model, use the same settings supported by developer workers:

```yaml
subagents:
  developer:
    type: codex
judge:
  backend:
    type: claude-code
    model: your-judge-model
  max_concurrent: 4
```

`codex` and `claude-code` use Arena's built-in ACP launch presets. The optional
`model` value must be supported by the selected harness. For a custom ACP
adapter, configure its command and the environment variable names it needs:

```yaml
judge:
  backend:
    type: acp
    command: my-acp-agent
    args: []
    env: [CUSTOM_MODEL_API_KEY]
    model: provider/model-name
```

Configure custom API base URLs and provider options in the selected harness,
using that harness's supported settings. Arena does not translate
OpenAI-compatible endpoint settings into harness configuration. Judge ACP
permission requests are always denied, even when the backend configuration sets
a different `permission_policy`. Built-in Codex reviewers use `read-only`
session mode. Other ACP backends retain their configured mode; the selected
harness's sandbox governs filesystem access.

## Configure Authentication

Authenticate the ACP harness using its supported login or API-key workflow.
For credentials supplied through Arena's environment file, run:

```bash
inventory-arena edit secrets
```

Add the variable named in the custom adapter's `env` list and enter its value
in the editor. Never place secret values in `config.yaml`, command arguments,
or chat. The built-in presets pass `OPENAI_API_KEY` for Codex and
`ANTHROPIC_API_KEY` for Claude Code when those variables are set.

Restart Arena after changing backend configuration or secrets. A completed
experiment job that reaches review checks the selected harness, model, and
authentication end to end. Inspect the judge subagent job and Arena logs when a
review is blocked; readiness alone does not prove the harness can authenticate
or complete a review.

When upgrading, remove the old `judge.model` and `judge.tool_call_limit` fields.
They are no longer accepted. Existing secrets can remain in the environment
file, but the default judge does not use `OPENROUTER_API_KEY`.
