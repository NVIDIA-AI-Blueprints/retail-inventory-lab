# Configure Custom Model Endpoints

Inventory Agent can use any endpoint that implements the OpenAI-compatible
chat-completions API. The model must support streaming responses and tool
calling well enough to operate the internal judge.

Open the active configuration with:

```bash
inventory-agent edit config
```

Configure the judge model:

```yaml
judge:
  model:
    url: https://models.example.com/v1
    name: provider/model-name
    api_key_var: CUSTOM_MODEL_API_KEY
    temperature: 0
    max_retries: 3
    empty_response_retries: 5
    timeout: 120
```

- `url` is the API base URL, usually ending in `/v1`. Do not include
  `/chat/completions`; Inventory Agent adds the operation path.
- `name` is the exact model identifier accepted by the provider.
- `api_key_var` names the environment variable containing the credential. It
  is not the credential itself.
- `temperature` controls sampling randomness from `0` through `2` and defaults
  to the lowest sampling randomness at `0`.
- `max_retries` controls request retries, `empty_response_retries` controls
  retries for responses without assistant text or tool calls, and `timeout` is
  measured in seconds.

## Configure Authentication

Edit the Inventory Agent secret file:

```bash
inventory-agent edit secrets
```

Add the variable named by `api_key_var` and enter its value in the editor:

```dotenv
CUSTOM_MODEL_API_KEY=
```

Never place the secret value in `config.yaml`, a VS Code setting, a command
argument, or chat. For a local endpoint that does not require authentication,
omit `api_key_var` or set it to `null`:

```yaml
judge:
  model:
    url: http://localhost:11434/v1
    name: local-model
    api_key_var: null
```

## Validate the Configuration

Run:

```bash
inventory-agent doctor
inventory-agent arena run
```

The configuration editor validates YAML and the supported schema. `doctor`
checks that each configured secret variable exists, but it does not prove that
the remote endpoint, model identifier, credentials, tool calling, or streaming
behavior works. A completed experiment job that reaches the judge provides the
end-to-end model check.

If a request fails, verify the base URL, model identifier, secret-variable name,
provider account access, and endpoint support for OpenAI-compatible tool calls.
Inventory Agent does not currently expose configuration for arbitrary custom
HTTP headers or provider-specific request fields.

## Scope

`judge.model` configures only the internal judge. It does not configure
[AIQ](https://build.nvidia.com/nvidia/aiq), the AIQ researcher, an external
manager, or an ACP coding subagent. Configure those runtimes through their own
supported model settings.
