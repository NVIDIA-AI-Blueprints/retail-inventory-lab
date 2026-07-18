---
name: aiq-deploy-opinions
description: Install, configure, start, stop, inspect, or troubleshoot Inventory Agent's packaged NVIDIA AI-Q research backend. Use for the supported local Docker Compose deployment, AIQ model or search credentials, lifecycle commands, researcher enablement, or deciding when an advanced upstream deployment is required.
---

# Operate the Packaged AIQ Backend

Use the Inventory Agent CLI for the supported local AIQ deployment. Do not
clone the AIQ repository, install another deployment skill, or run Docker
Compose directly for this path.

## Install

1. Tell the user to run `inventory-agent edit secrets` in a terminal.
2. Require `OPENROUTER_API_KEY` and `TAVILY_API_KEY` for the default profile.
   Never request, read, print, or write their values.
3. Tell the user to run `inventory-agent aiq install`.
4. Tell the user to restart Inventory Agent after installation.

The install command owns prerequisite checks, packaged-file installation,
image pulls, Compose startup, health waiting, and the `subagents.researcher`
configuration update. Do not repeat those operations manually.

The packaged profile:

- runs the pinned `nvcr.io/nvidia/blueprint/aiq-agent:2.1.0` image;
- forces `linux/amd64` because that image has no native ARM variant;
- starts the AIQ backend and PostgreSQL without fixed container names;
- publishes AIQ only on `127.0.0.1`;
- keeps PostgreSQL off host ports;
- preserves AIQ and PostgreSQL data in named volumes;
- defaults all model roles to OpenRouter-backed Nemotron models.

## Configure

Inventory Agent passes `~/.inventory-agent/.env`, or the file selected by
`AGENT_ENV_FILE`, directly to Docker Compose. The default secret file contains
an `# AIQ Config` block. Common and role-specific base URL and API-key
overrides remain commented out until the user chooses to configure them.

Do not edit the application-owned Compose, workflow, or database initialization
files under `~/.inventory-agent/aiq`. Rerunning `aiq install` replaces them with
the installed package version.

## Operate

Use only these lifecycle commands for the supported deployment:

```bash
inventory-agent aiq start
inventory-agent aiq stop
inventory-agent aiq status
inventory-agent aiq logs
inventory-agent aiq logs --follow
```

`stop` preserves named volumes. Do not delete volumes unless the user
explicitly requests destructive cleanup and a separate supported command is
added.

## Keep the runtime boundary

AIQ is an external research service. Route research through
`dispatch_experiment_research` and the subagent service. Never call AIQ
endpoints directly from the manager.

Use the upstream `aiq-deploy` skill only when the user explicitly requests an
unsupported deployment such as Kubernetes, a browser UI, a source build, or a
shared remote service. Do not mix upstream lifecycle commands with the packaged
local deployment.
