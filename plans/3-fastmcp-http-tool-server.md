# FastMCP HTTP Tool Server Plan

## Goal

Expose all manager-facing tools from `QueryToolsMiddleware`,
`ExperimentToolsMiddleware`, and `SubagentToolsMiddleware` through a FastMCP
Streamable HTTP endpoint mounted at `/mcp` in the existing Inventory Agent
FastAPI/Uvicorn process.

Keep DeepAgents and MCP on one shared tool implementation. Preserve
`ExperimentQueryService`, `ExperimentService`, and `SubagentService` as the
only application boundaries used by the tools.

## Tool Surface

Expose these 15 tools without renaming them:

| Owner | Tools |
| --- | --- |
| Experiment query | `list_experiments`, `get_experiment`, `get_experiment_activity`, `list_subagents`, `get_subagent_status`, `get_subagent_job`, `list_subagent_jobs` |
| Experiment workflow | `create_experiment`, `update_experiment`, `set_experiment_status`, `finalize_experiment`, `dispatch_experiment_research`, `dispatch_experiment_development`, `continue_experiment_job` |
| Subagent workflow | `stop_subagent` |

The middleware system-prompt additions remain DeepAgents-only behavior. MCP
exposes the tools, schemas, descriptions, and results, not manager prompt text.

## Architecture Decisions

- Use the maintained standalone `fastmcp` package and pin an exact version in
  `agent/pyproject.toml` after validating its supported Python range.
- Use Streamable HTTP. Do not add a second Uvicorn process or port.
- Build a purpose-specific FastMCP server rather than deriving tools from the
  existing REST/OpenAPI routes; most workflow mutations are not REST routes.
- Mount the FastMCP ASGI application at `/mcp` before the Dashboard's `/`
  static-file mount.
- Give FastAPI the FastMCP application's lifespan. Remove `lifespan="off"`
  from the embedded Uvicorn configuration so FastMCP session management starts
  and stops correctly.
- Keep service startup, reconciliation, and shutdown owned by `Application`.
  FastMCP receives the already-constructed service instances and must not open
  registries or create backends itself.
- Return the same JSON-compatible results and corrective domain errors through
  both transports. Unexpected and infrastructure failures remain visible.
- Keep the default API binding at `127.0.0.1`. Treat non-loopback mutation
  access as unsupported until authentication is configured.

## Implementation

### 1. Extract shared tool operations

- Move each tool's callable behavior out of its private middleware factory into
  package-local, transport-neutral async functions or operation objects.
- Keep the existing Pydantic argument models as the authoritative input
  contracts. Add explicit argument models to query tools where generated
  schemas are currently implicit.
- Make every operation async, including lightweight reads, so LangChain and
  FastMCP share one invocation path and blocking behavior cannot diverge.
- Preserve the existing tool names, descriptions, argument defaults, enum
  validation, response serialization, and domain-error handling.
- Have the three middleware classes wrap these shared operations as LangChain
  tools. Do not make middleware classes dependencies of the MCP server.

### 2. Add the FastMCP server module

- Add `agent/src/services/mcp/` with a builder that accepts
  `ExperimentQueryService`, `ExperimentService`, and `SubagentService`.
- Construct `FastMCP("Inventory Agent Tools")` and register wrappers for all
  15 shared operations.
- Tag tools as `query` or `mutation` so future authorization policy can separate
  read and write access.
- Return structured JSON objects where practical. If preserving the current
  JSON-string result is necessary for exact parity, document and contract-test
  that choice before changing response shapes.
- Expose only tools in the first version; do not add MCP resources, prompts,
  elicitation, sampling, or background-task support.

### 3. Mount MCP in the existing API service

- Pass the experiment and subagent owning services, or the built MCP server,
  into `APIService.from_config()` during `Application.bootstrap()`.
- Build the FastMCP HTTP ASGI app with its internal path set for mounting at
  `/mcp`.
- Create the FastAPI app with the FastMCP lifespan and mount MCP before the
  Dashboard catch-all route.
- Keep `/api/*`, `/events`, `/health`, `/ready`, and Dashboard behavior
  unchanged.
- Consider MCP ready only after the owning services have completed startup and
  reconciliation; retain the existing `Application.start()` order.
- Shut down MCP sessions before the shared services and registries are closed.

### 4. Define remote request metadata behavior

- Do not expose LangChain `ToolRuntime` as an MCP argument.
- For dispatch, continuation, and stop calls, derive optional routing metadata
  from validated MCP HTTP headers or FastMCP request context.
- Define headers for `assistant_thread_id` and `assistant_workspace_root`, with
  length and path validation. Omitted headers produce no ACP routing metadata.
- Pass normalized metadata through the existing service APIs so job events can
  still reach the correct assistant session when the caller supplies it.
- Do not accept arbitrary launch-metadata dictionaries from clients.
- Document that MCP clients without assistant metadata can manage work and
  query results, but do not receive ACP-session-specific completion routing.

### 5. Add configuration and access controls

- Extend `APIConfig` with an explicit MCP enable flag, defaulting to enabled for
  loopback deployments, and a configurable mount path defaulting to `/mcp`.
- Validate that the mount path is absolute, non-root, and does not collide with
  `/api`, `/events`, `/health`, `/ready`, or Dashboard routes.
- Refuse startup when mutation tools are enabled on a non-loopback host without
  an authentication configuration. Do not rely on CORS as access control.
- Keep authentication provider selection as a follow-up unless the first
  deployment must bind beyond loopback. Preserve FastMCP tool tags so read and
  mutation scopes can be added without redefining tools.
- Log MCP startup, shutdown, and tool names without logging prompts, reports,
  credentials, or tool results.

### 6. Test transport parity and lifecycle

- Unit-test the shared operations independently of LangChain and MCP.
- Keep the existing middleware tests and assert that their tool names and
  schemas remain unchanged.
- Use a FastMCP in-memory client for fast contract tests covering tool listing,
  schemas, successful calls, and corrective domain errors.
- Add mounted-ASGI tests using `httpx` for MCP initialization, tool discovery,
  calls, invalid inputs, and unknown tools at `/mcp`.
- Parameterize representative query and mutation cases across LangChain and
  MCP adapters to prove response parity.
- Test dispatch and stop metadata with headers present and absent.
- Test startup and shutdown repeatedly to catch leaked FastMCP sessions or
  background tasks.
- Test that REST, SSE, health/readiness, and Dashboard routes still work with
  the MCP mount enabled and disabled.
- Test non-loopback startup rejection when mutation tools lack authentication.

### 7. Document client usage

- Update agent configuration and API documentation with the MCP enable flag,
  URL, loopback security boundary, and routing headers.
- Add one client configuration example using
  `http://127.0.0.1:8080/mcp`.
- Add a short inspection example that lists the 15 tools and invokes one query
  tool through a FastMCP client.
- State clearly that mutation tools operate on the live Inventory Agent
  registries and subagent backends.

## Rollout Order

1. Land shared operations while keeping only the existing middleware adapters
   active.
2. Add the FastMCP server and in-memory parity tests.
3. Mount `/mcp` on loopback and validate all 15 tools end to end.
4. Add configuration, documentation, and startup safety checks.
5. Add authenticated non-loopback access only when a deployment requires it.

## Validation

Run from the repository root:

```bash
uv lock
uv run --directory agent python -m ruff check src tests
uv run --directory agent python -m mypy src
uv run --directory agent python -m pytest \
  tests/test_experiment_query.py \
  tests/test_experiment_middleware.py \
  tests/test_subagent_middleware.py \
  tests/test_api_service.py \
  tests/test_mcp_service.py -q
git diff --check
```

Run the full agent test suite after focused checks pass. Connect a real MCP
client to the running loopback endpoint and confirm discovery and one safe
query call before declaring the transport complete.

## Non-Goals

- Separating the services into the durable daemon described by
  `plans/3-resilient-subagent-daemon.md`.
- Replacing the manager's in-process tools with an MCP client.
- Moving experiment or subagent rules into the transport layer.
- Exposing registries or backend clients directly.
- Replacing the existing REST API or SSE event stream.
- Enabling unauthenticated mutation tools on a remote interface.
- Changing experiment lifecycle, subagent execution, or event semantics.

## Completion Checklist

- [ ] One shared implementation backs every LangChain and MCP tool.
- [ ] FastMCP lists exactly the expected 15 tools with stable schemas.
- [ ] `/mcp` shares the existing FastAPI/Uvicorn host and port.
- [ ] FastMCP lifespan starts and stops cleanly with the API service.
- [ ] Query, experiment, and subagent operations preserve service ownership.
- [ ] Remote calls never receive or forge a LangChain `ToolRuntime`.
- [ ] Optional assistant routing metadata is validated and preserved.
- [ ] Non-loopback mutations require authentication.
- [ ] Existing REST, SSE, Dashboard, ACP, and DeepAgents behavior is unchanged.
- [ ] Focused and full agent validation passes.
