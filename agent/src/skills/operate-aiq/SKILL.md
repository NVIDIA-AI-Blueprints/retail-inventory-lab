---
name: operate-aiq
description: Find, install, configure, start, stop, inspect, or troubleshoot Inventory Agent's locally managed NVIDIA AI-Q research backend. Use when the user asks whether AIQ is running, needs its local URL, wants to enable research, or needs help with the supported AIQ CLI workflow.
---

# Operate AIQ

Use the Inventory Agent CLI for the supported local AIQ deployment. Do not
clone AIQ, install another deployment skill, or run Docker Compose directly.

## Find the configured AIQ service

Treat the assistant configuration selected by `$AGENT_CONFIG` as the source of
truth. Read `subagents.researcher` from that file:

- `type: aiq` means AIQ is configured;
- `url` is the endpoint used by the subagent service;
- `type: disabled` means research is not enabled.

Do not assume the default config path or reconstruct the URL from `.env`. Use
`inventory-agent aiq status` to confirm that the locally managed services are
running. Use `inventory-agent aiq logs` when the user asks to inspect service
output.

The packaged deployment binds only to host loopback. On a remote machine, its
`127.0.0.1` URL belongs to that machine, not necessarily the user's laptop.

## Install

1. Instruct the user to run `inventory-agent edit secrets` in a terminal.
2. Tell them to set `OPENROUTER_API_KEY` and `TAVILY_API_KEY` for the default
   profile. Never request, read, print, or write their values.
3. Instruct the user to run `inventory-agent aiq install`.
4. Tell them to restart Inventory Agent after installation.

The install command checks prerequisites, installs the packaged deployment,
pulls images, starts and health-checks the services, and updates
`subagents.researcher`. Do not duplicate these operations manually.

The packaged profile retains `linux/amd64` emulation because the AIQ image has
no native ARM variant. It exposes AIQ on loopback, keeps PostgreSQL off host
ports, preserves data in named volumes, and defaults to OpenRouter-backed
Nemotron models.

## Configure

Inventory Agent passes the environment file selected by `$AGENT_ENV_FILE` to
Docker Compose. Its `# AIQ Config` block supports common and role-specific
model base URLs and API keys. Direct the user to `inventory-agent edit secrets`
for secret changes; never inspect the file or secret values.

Do not edit files under `~/.inventory-agent/aiq`. They are application-owned
and replaced when `inventory-agent aiq install` runs again.

## Operate

Use these commands for the managed deployment:

```bash
inventory-agent aiq start
inventory-agent aiq stop
inventory-agent aiq status
inventory-agent aiq logs
inventory-agent aiq logs --follow
```

`stop` preserves named volumes. Do not delete volumes unless the user
explicitly requests destructive cleanup and a supported command exists.

## Keep the runtime boundary

AIQ is an external research service. Route research through
`dispatch_experiment_research` and the subagent service. Never call AIQ
endpoints directly from the manager agent.
