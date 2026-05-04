# codex-deepseek-proxy

A local proxy that enables [OpenAI Codex CLI](https://github.com/openai/codex) to work with [DeepSeek V4 Pro](https://www.deepseek.com/) (and other DeepSeek models) — including full plugin/MCP tool support (Gmail, GitHub, Google Calendar, Todoist, PostHog, etc.).

## Why?

Codex CLI v0.125+ requires all providers to speak the **Responses API** streaming protocol. DeepSeek's API is OpenAI Chat Completions compatible but doesn't support Responses API. This proxy bridges the gap and handles several DeepSeek-specific quirks:

- Translates Responses API SSE ↔ Chat Completions SSE
- Smart tool filtering (348 tools → 128 max, intent-based prioritization)
- Removes meta-tools that confuse DeepSeek (`spawn_agent`, `read_mcp_resource`)
- Fixes namespace routing so Codex's MCP tools resolve correctly
- Recovers tool calls that DeepSeek leaks as plain text (DSML format)

## Quick Start

### 1. Get a DeepSeek API key

Sign up at [platform.deepseek.com](https://platform.deepseek.com/) and create an API key.

```bash
export DEEPSEEK_API_KEY="sk-your-key-here"
```

Or store in macOS Keychain:
```bash
security add-generic-password -a "$USER" -s codex-deepseek-api-key -w "sk-your-key-here"
```

### 2. Install the proxy

```bash
git clone https://github.com/rodas-j/codex-deepseek-proxy.git  # or your fork
cd codex-deepseek-proxy
```

No dependencies beyond Python 3.10+ (stdlib only).

### 3. Configure Codex CLI

Add to `~/.codex/config.toml`:

```toml
[model_providers.deepseek]
name = "DeepSeek via local Responses proxy"
base_url = "http://127.0.0.1:11435/v1"
wire_api = "responses"
requires_openai_auth = false
stream_idle_timeout_ms = 300000

[profiles.deepseek-v4-pro]
model_provider = "deepseek"
model = "deepseek-v4-pro"
model_context_window = 1000000
model_max_output_tokens = 32768

[profiles.deepseek-v4-pro.features]
tool_search = false
tool_search_always_defer_mcp_tools = false

[profiles.deepseek-v4-flash]
model_provider = "deepseek"
model = "deepseek-v4-flash"
model_context_window = 1000000
model_max_output_tokens = 32768

[profiles.deepseek-v4-flash.features]
tool_search = false
tool_search_always_defer_mcp_tools = false
```

### 4. Run

```bash
# Terminal 1: Start the proxy
python3 deepseek_responses_proxy.py

# Terminal 2: Use Codex with DeepSeek
codex --profile deepseek-v4-pro
```

## How It Works

```
┌─────────────┐   Responses API (SSE)   ┌─────────────────┐   Chat Completions   ┌──────────────┐
│  Codex CLI  │ ◄──────────────────────► │  This Proxy     │ ──────────────────── │  DeepSeek    │
│  (plugins)  │   localhost:11435        │  (Python 3.10+) │   api.deepseek.com   │  V4 Pro      │
└─────────────┘                          └─────────────────┘                      └──────────────┘
```

The proxy handles:
1. **Protocol translation**: Responses API SSE events ↔ Chat Completions streaming
2. **Tool filtering**: Reduces 348 tools to ≤128 based on user intent (keyword matching)
3. **Namespace management**: Splits/joins namespaced tool names for Codex's MCP router
4. **Error recovery**: Catches tool calls leaked as plain text by DeepSeek

## Verified Working

| Plugin | Status | Example |
|--------|--------|---------|
| Gmail | Working | "Check my inbox" → calls `gmail___search_emails` |
| GitHub | Working | "Show my recent PRs" → calls `github___get_users_recent_prs_in_repo` |
| Google Calendar | Working | "What's on my schedule?" → calls `google_calendar___search_events` |
| Todoist | Working | "Show my tasks" → calls `todoist___find_tasks` |
| PostHog | Working | "Show dashboards" → calls `posthog___dashboards_get_all` |
| Shell/exec | Working | Standard command execution |
| computer-use | Limited | Needs multimodal support (screenshots) |
| browser-use | Not supported | Requires OpenAI's `node_repl` backend |

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `DEEPSEEK_API_KEY` | — | DeepSeek API key (or use Keychain) |
| `DEEPSEEK_API_URL` | `https://api.deepseek.com/chat/completions` | Upstream API endpoint |
| `DEEPSEEK_PROXY_HOST` | `127.0.0.1` | Proxy listen host |
| `DEEPSEEK_PROXY_PORT` | `11435` | Proxy listen port |
| `DEEPSEEK_MODEL` | `deepseek-v4-pro` | Default model if not specified |
| `DEEPSEEK_MAX_TOKENS` | — | Override max output tokens |
| `DEEPSEEK_THINKING` | `disabled` | Enable/disable thinking mode |
| `DEEPSEEK_REASONING_EFFORT` | — | Reasoning effort level |
| `DEEPSEEK_KEYCHAIN_SERVICE` | `codex-deepseek-api-key` | macOS Keychain service name |

### Tool Filtering

The proxy automatically detects which tools are relevant based on your prompt:

- Email-related → Gmail tools prioritized
- Code-related → GitHub tools prioritized
- Analytics → PostHog tools prioritized
- Scheduling → Calendar tools prioritized

You can adjust domain keywords and caps in the `DOMAIN_KEYWORDS` and `DOMAIN_CAPS` dicts in the proxy.

## Known Limitations

- **tool_search disabled**: Codex's built-in tool search has a bug with non-native providers ([#20574](https://github.com/openai/codex/issues/20574)). The proxy's smart filter is a better solution.
- **browser-use**: Requires OpenAI's Node REPL backend — won't work through DeepSeek.
- **computer-use**: Needs multimodal (screenshot processing). May not work without vision support.
- **Token usage**: DeepSeek streaming doesn't report token counts the same way; Codex shows 0.
- **Model metadata warning**: Codex logs "Model metadata not found" — harmless.

## Contributing

PRs welcome! Areas that could use help:

- [ ] Support for other Chat Completions providers (Claude, Gemini, Llama, etc.)
- [ ] Better tool filtering heuristics (maybe embedding-based similarity?)
- [ ] Vision/multimodal passthrough for computer-use
- [ ] Automated tests for the protocol translation
- [ ] Configurable tool filter rules (YAML/TOML config file)
- [ ] Docker/systemd setup for running as a service

## License

MIT
