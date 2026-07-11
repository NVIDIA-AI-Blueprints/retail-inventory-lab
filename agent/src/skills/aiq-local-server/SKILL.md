---
name: aiq-local-server
description: Connect to and submit jobs to a local AIQ research server running at localhost:8000
version: "1.0.0"
metadata:
  author: "Inventory Lab Agent"
  tags:
    - aiq
    - research
    - local-server
---

# AIQ Local Server Skill

Use this skill to interact with a locally running AIQ research server at `http://localhost:8000`.

## Server Location

The AIQ server runs at: **`http://localhost:8000`**

## Environment Variable

Set the `AIQ_SERVER_URL` environment variable to point to the local server:

```bash
export AIQ_SERVER_URL=http://localhost:8000
```

Or prefix individual commands:

```bash
AIQ_SERVER_URL=http://localhost:8000 python3 /path/to/aiq.py <command>
```

## Available Agent Types

Run this to see available agents:
```bash
AIQ_SERVER_URL=http://localhost:8000 python3 /path/to/aiq.py agents
```

Returns:
- `shallow_researcher` - Quick single-turn research
- `deep_researcher` - Comprehensive multi-loop deep research

## Submitting Jobs (Fire-and-Forget)

Submit a job without waiting for completion:

```bash
AIQ_SERVER_URL=http://localhost:8000 python3 /path/to/aiq.py submit "your research query" [agent_type]
```

**Examples:**
```bash
# Shallow research (default)
AIQ_SERVER_URL=http://localhost:8000 python3 /path/to/aiq.py submit "modern trends in acoustic guitar design"

# Deep research
AIQ_SERVER_URL=http://localhost:8000 python3 /path/to/aiq.py submit "comprehensive analysis of guitar market trends" deep_researcher
```

**Response format:**
```json
{
  "job_id": "uuid-here",
  "status": "submitted",
  "agent_type": "shallow_researcher",
  "error": null,
  "created_at": "2026-07-10T06:33:03.719440+00:00"
}
```

**Save the `job_id`** - you'll need it to check status later.

After submitting, treat the job as asynchronous background work. Do not poll,
stream, or wait until the job is done unless the user explicitly asks you to
check progress or wait for completion. Record the `job_id`, continue with other
useful work, and expect the manager/user to send you a reminder when the AIQ job
is complete and ready to retrieve.

## Checking Job Status Later

Check status without blocking:

```bash
AIQ_SERVER_URL=http://localhost:8000 python3 /path/to/aiq.py status <job_id>
```

**Status values:**
- `submitted` - Job accepted, not yet processing
- `running` - Actively researching
- `completed` / `success` - Done, report available
- `failed` / `failure` / `cancelled` - Error occurred

## Getting the Final Report

Once status shows `completed` or `success`:

```bash
AIQ_SERVER_URL=http://localhost:8000 python3 /path/to/aiq.py report <job_id>
```

## Full Workflow Example

```bash
# 1. Set env var (optional, can prefix each command instead)
export AIQ_SERVER_URL=http://localhost:8000

# 2. Submit job
python3 /path/to/aiq.py submit "your query" deep_researcher
# -> returns job_id: "abc-123..."

# 3. Do other work...

# 4. Wait for the manager/user reminder that the job is complete

# 5. Get report after that reminder
python3 /path/to/aiq.py report abc-123...
```

## Other Useful Commands

```bash
# Stream live SSE events from a running job
AIQ_SERVER_URL=http://localhost:8000 python3 /path/to/aiq.py stream <job_id>

# Cancel a running job
AIQ_SERVER_URL=http://localhost:8000 python3 /path/to/aiq.py cancel <job_id>

# Get event-store artifacts (tool calls, steps, sources)
AIQ_SERVER_URL=http://localhost:8000 python3 /path/to/aiq.py state <job_id>
```

## Notes

- Replace `/path/to/aiq.py` with the actual path to the `aiq.py` script in your environment
- Authentication uses cached Starfleet credentials (NVIDIA SSO). Run `aiq.py check-auth` first to verify.
- Deep research jobs can take several minutes. The default pattern is
  fire-and-forget: submit once, save the `job_id`, and do not poll until
  completion unless specifically asked. The manager/user will remind you when
  the result is ready.
