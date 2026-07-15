---
name: aiq-deploy-opinions
description: Apply Inventory Lab's opinions when installing, configuring, upgrading, validating, or troubleshooting NVIDIA AI-Q as the research backend for Inventory Lab Assistant. Use with the upstream aiq-deploy skill for backend-only deployment, AIQ Docker Compose decisions, model-role configuration, or deciding which Inventory Lab deployment opinions belong upstream.
---

# AIQ Deploy Opinions

Deploy AI-Q as an external research service. Keep Inventory Lab Assistant coupled only to its HTTP API.

Within Inventory Lab Assistant, route every research request through
`dispatch_experiment_research` and the subagent service. Never install or invoke
`aiq-research`, run its helper directly, or call AI-Q endpoints from the manager.
Use `aiq-deploy` only for infrastructure lifecycle and deployment validation.

## Apply the ownership boundary

- Let upstream `aiq-deploy` own repository discovery, prerequisites, secrets setup, service lifecycle, database initialization, and base validation.
- Let Inventory Lab own only its deployment profile and tested compatibility contract.
- Do not copy or fork upstream Compose services, PostgreSQL initialization, or full workflow configuration.
- Use an Inventory Lab override only for behavior upstream cannot express.

If the upstream `aiq-deploy` skill is installed, follow it for operational steps while applying this profile. Its references to handing work to `aiq-research` do not apply inside Inventory Lab Assistant; hand the verified URL to the configured AI-Q subagent backend instead. If `aiq-deploy` is missing, ask before installing the verified NVIDIA skill:

```bash
npx skills add nvidia/skills --skill aiq-deploy --yes
```

Do not claim that a newly installed skill is active until the harness has reloaded it. Use official AI-Q deployment documentation as the fallback for the current turn.

## Select the deployment

Use the upstream Docker Compose **Agent Skill backend** mode:

- Start `aiq-agent` and its PostgreSQL dependency.
- Do not start the AI-Q browser frontend unless requested.
- Prefer the published backend image over a local source build.
- Pin the image to the Inventory Lab-tested AI-Q release. The current baseline is `2.1.0`; update the pin only with compatibility validation.
- Use the Compose project name `inventory-lab-aiq` instead of fixed container names.
- Bind the backend host port to `127.0.0.1` by default.
- Keep PostgreSQL off host ports unless the user explicitly needs direct database access.
- Keep AI-Q data and PostgreSQL data in named volumes.
- Do not force `linux/amd64`; add platform emulation only after verifying the selected image lacks a native image for the host.

Use `REQUIRE_AUTH=false` only for a local, single-user service bound to loopback. Require authentication before any shared or externally reachable deployment.

## Preserve the valuable configuration

Start from the workflow config shipped by the pinned AI-Q release. Preserve its current schema, data-source registry, tools, and database behavior.

The Inventory Lab profile may parameterize these model roles independently:

| Role | Model | Base URL | API key |
| --- | --- | --- | --- |
| Intent | `AIQ_INTENT_LLM_MODEL` | `AIQ_INTENT_LLM_BASE_URL` | `AIQ_INTENT_LLM_API_KEY` |
| Research | `AIQ_RESEARCH_LLM_MODEL` | `AIQ_RESEARCH_LLM_BASE_URL` | `AIQ_RESEARCH_LLM_API_KEY` |
| Deep research | `AIQ_DEEP_LLM_MODEL` | `AIQ_DEEP_LLM_BASE_URL` | `AIQ_DEEP_LLM_API_KEY` |
| Summary | `AIQ_SUMMARY_LLM_MODEL` | `AIQ_SUMMARY_LLM_BASE_URL` | `AIQ_SUMMARY_LLM_API_KEY` |

Allow a common model base URL and key as fallbacks, but prefer upstream-standard environment names when they are sufficient. Pass search-provider variables only when the selected workflow uses them.

Keep custom configuration as a small, reviewable delta from the pinned upstream file. When upstream supports a required option directly, delete the local customization.

## Handle secrets safely

- Create an ignored `.env` from upstream's example without overwriting an existing file.
- Check only whether secrets are present; never print their values.
- Ask the user to edit the secret file outside chat when credentials are missing.
- Never place secrets in Compose YAML, workflow YAML, examples, shell history, or logs.

## Validate before reporting success

Run the upstream deployment validation, then confirm the infrastructure portion
of the Inventory Lab contract:

1. Compose configuration renders successfully.
2. Only the backend and PostgreSQL services are required.
3. PostgreSQL reports healthy without a host port.
4. `GET /health` succeeds at the configured loopback URL.
5. AI-Q exposes the async job API required by Inventory Lab Assistant.
6. A shallow smoke request succeeds when credentials are configured.

## Enable the assistant researcher

After AI-Q validation succeeds, update Inventory Lab Assistant without asking
the user to edit YAML:

1. Read the active assistant configuration path from `AGENT_CONFIG`. Do not
   assume the default path.
2. Preserve the complete file except for `subagents.researcher`.
3. Set the researcher to the verified AI-Q URL:

   ```yaml
   researcher:
     type: aiq
     url: http://localhost:8000
   ```

   Substitute the actual verified URL when the port or host differs.
4. Do not write credentials into assistant configuration. AI-Q secrets remain
   in its ignored `deploy/.env`.
5. Run `inventory-lab-assistant doctor` and confirm its backend summary shows
   the verified AI-Q URL.
6. Tell the user to restart Inventory Lab Assistant because it loads subagent
   configuration at startup.

Do not enable the researcher before AI-Q passes its contract checks. If the
configuration update fails, leave the verified service running, report its URL,
and state clearly that research remains disabled.

Report the pinned AI-Q version, server URL, services started, validation
performed, assistant configuration updated, restart required, and any skipped
credential-dependent check. Never report readiness from container state alone.

## Keep upgrades narrow

For an AI-Q upgrade:

1. Read the target release's upstream Compose, database initialization, workflow config, and `aiq-deploy` skill.
2. Update the image pin.
3. Rebase the small Inventory Lab configuration delta.
4. Re-run health, async-job, shallow-request, and assistant integration checks.
5. Remove local opinions accepted upstream.

Never carry forward a copied upstream database initializer.
