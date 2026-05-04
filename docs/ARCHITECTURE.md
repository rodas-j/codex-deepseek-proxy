# DeepSeek V4 Pro + OpenAI Codex CLI: Full Integration Guide

## Problem Statement

OpenAI Codex CLI (v0.128.0) supports custom model providers, but **tool calls — especially plugin tools like Gmail, Google Calendar, Todoist, PostHog, and GitHub — did not work** when using DeepSeek V4 Pro as the model via `codex --profile deepseek-v4-pro`.

### Root Cause Chain

The failure wasn't a single bug — it was four compounding issues:

1. **Wire format mismatch**: Codex v0.125+ dropped `wire_api = "chat"` for custom providers. All providers must now speak the Responses API streaming protocol. DeepSeek's API is OpenAI Chat Completions compatible, not Responses API.

2. **348 tools sent to a model with a 128 tool limit**: Codex sends every registered tool (Gmail, GitHub, PostHog, Calendar, Todoist, Vercel, Zillow, DoorDash, computer-use, etc.) to the model. DeepSeek V4 Pro chokes on 348 tools and resorts to generic meta-tools instead of calling the right ones.

3. **Namespace tool conversion bug**: Codex sends MCP tools grouped in namespaces (`{type: "namespace", name: "mcp__codex_apps", tools: [...]}`). The inner tools use a flat format `{type: "function", name: "gmail___search_emails", parameters: {...}}` but the proxy expected a nested format `{type: "function", function: {name: ...}}`. Result: all 334 MCP/plugin tools were silently dropped during conversion, leaving only 14 core tools.

4. **Missing namespace in tool call responses**: When DeepSeek calls a tool like `mcp__codex_apps__gmail___search_emails`, Codex's internal router needs both `namespace: "mcp__codex_apps"` and `name: "gmail___search_emails"` to resolve the MCP tool. The proxy was returning the flattened name with no namespace, causing `unsupported call` errors.

---

## Architecture

```
┌─────────────────┐     Responses API (SSE)     ┌──────────────────────┐
│   Codex CLI      │ ◄──────────────────────────► │  Local Python Proxy  │
│  (Rust binary)   │    http://127.0.0.1:11435   │  deepseek_responses  │
│                  │                              │  _proxy.py           │
└─────────────────┘                              └──────────┬───────────┘
        │                                                    │
        │  MCP tools executed locally                        │ Chat Completions API
        │  (Gmail, Calendar, PostHog, etc.)                  │ (streaming)
        ▼                                                    ▼
┌─────────────────┐                              ┌──────────────────────┐
│  codex_apps MCP  │                              │  api.deepseek.com    │
│  posthog MCP     │                              │  /chat/completions   │
│  computer_use    │                              └──────────────────────┘
└─────────────────┘
```

The proxy translates between:
- **Inbound**: Codex's Responses API format (SSE streaming, `response.output_item.done`, etc.)
- **Outbound**: DeepSeek's Chat Completions format (SSE streaming, `choices[0].delta`, etc.)

---

## Investigation Process

### Phase 1: Basic Connectivity

**Goal**: Get Codex talking to DeepSeek at all.

1. Discovered Codex v0.125+ requires `wire_api = "responses"` — no more `wire_api = "chat"`.
2. Built initial proxy (`deepseek_responses_proxy.py`) bridging Responses API to Chat Completions.
3. Fixed models endpoint — Codex expects a `models` field (not just `data`) in `/v1/models`.
4. Proxy successfully handled basic text generation and shell tool calls.

### Phase 2: Plugin Tools Not Working

**Symptom**: Asked DeepSeek to "check my Gmail" — it spawned an agent, tried `read_mcp_resource(server="gmail")`, got `unknown MCP server 'gmail'`.

**Investigation**:
- Used `codex exec --json` to stream JSONL events and inspect tool calls
- Checked proxy logs: "First request tools (348)" — tools WERE being sent
- Found 21 Gmail tools in the list (e.g., `mcp__codex_apps__gmail___search_emails`)
- DeepSeek was ignoring direct tools and using meta-tools as shortcuts

**Diagnosis**: Two problems — too many tools (348 > 128 limit), and DeepSeek preferring generic meta-tools over specific ones.

### Phase 3: Tool Filtering

**Approach**: Asked GPT-5.5 (via `codex exec`) for advice on filtering strategies.

**GPT-5.5's key recommendations**:
- Remove meta-tools entirely (`spawn_agent`, `read_mcp_resource`, `list_mcp_resources`, etc.)
- Use intent-based domain detection (keyword matching on user message)
- Priority buckets: core tools → active domains → small fallback from other domains
- Add system hint: "Use the available function tools directly"

Implemented `filter_tools_for_deepseek()` reducing 348 → ~114 tools.

### Phase 4: Namespace Conversion Bug

**Symptom**: Proxy logged "Tool filter: 14 -> 4" — only 14 tools after conversion, not 348.

**Root cause**: Added debug logging to see raw tool format:
```
Tool[0] format: type=function, keys=['type', 'name', 'description', 'strict', 'parameters']
response_tools_to_chat_tools: 29 raw -> 14 chat
```

29 raw tools (14 functions + 15 namespaces) but namespaces weren't expanding. The namespace handler did:
```python
inner = ns_tool.get("function") if ns_tool.get("type") == "function" else ns_tool
```
Codex sends inner tools as `{type: "function", name: "...", parameters: {...}}` — no nested `function` key. So `ns_tool.get("function")` returned `None`, and `if not inner: continue` skipped every MCP tool.

**Fix**: Check for flat format when nested lookup fails:
```python
if ns_tool.get("type") == "function" and isinstance(ns_tool.get("function"), dict):
    inner = ns_tool["function"]
elif ns_tool.get("type") == "function" and "name" in ns_tool:
    inner = ns_tool  # flat format
```

### Phase 5: Namespace Routing

**Symptom**: After filtering fix, DeepSeek correctly called `mcp__codex_apps__gmail___search_emails`, but Codex logged:
```
ERROR codex_core::tools::router: error=unsupported call: mcp__codex_apps__gmail___search_emails
```

**Root cause**: Codex's `build_tool_call()` creates `ToolName::new(namespace, name)` from the response. Without a `namespace` field, it tried to find a flat tool named `mcp__codex_apps__gmail___search_emails` — which doesn't exist. The tool is registered as namespace=`mcp__codex_apps`, name=`gmail___search_emails`.

**Fix**: Track namespace mappings during tool conversion, then split flattened names back in responses:
```python
# During conversion:
namespace_map[full_name] = namespace_name  # e.g., "mcp__codex_apps"

# In response:
def split_namespace(flattened_name):
    if flattened_name in namespace_map:
        ns = namespace_map[flattened_name]
        prefix = f"{ns}__"
        return ns, flattened_name[len(prefix):]  # ("mcp__codex_apps", "gmail___search_emails")
    return None, flattened_name

# Tool call item includes both fields:
item["namespace"] = ns
item["name"] = inner_name
```

---

## Solution: The Proxy (v0.3)

### File: `~/.codex/deepseek_responses_proxy.py`

A ~1000-line Python proxy that bridges Codex's Responses API to DeepSeek's Chat Completions API.

### Key Features

| Feature | Purpose |
|---------|---------|
| **Responses API → Chat Completions translation** | Converts SSE events between the two protocols |
| **Smart tool filtering** | 348 → ~114 tools, intent-based prioritization, under DeepSeek's 128 limit |
| **Meta-tool removal** | Blocks `spawn_agent`, `read_mcp_resource`, etc. that DeepSeek misuses |
| **Namespace splitting** | Restores `namespace` + `name` fields so Codex routes MCP tools correctly |
| **Plain-text tool call recovery** | Catches DeepSeek V4 bug where tool calls leak into content as JSON/DSML |
| **DSML parsing** | Handles `<｜DSML｜tool_calls>` markup that DeepSeek sometimes emits |
| **Conversation memory** | Tracks `previous_response_id` for multi-turn conversations |
| **System hint injection** | Tells DeepSeek to use direct tools, not meta-tools |

### Configuration: `~/.codex/config.toml`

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
tool_search = false                        # Broken for non-native providers (GitHub #20574)
tool_search_always_defer_mcp_tools = false  # Must also be disabled
```

### API Key Setup

Either:
```bash
export DEEPSEEK_API_KEY="sk-..."
```
Or add to macOS Keychain:
```bash
security add-generic-password -a "$USER" -s codex-deepseek-api-key -w "sk-..."
```

### Running

```bash
# Terminal 1: Start the proxy
python3 ~/.codex/deepseek_responses_proxy.py

# Terminal 2: Use Codex with DeepSeek
codex --profile deepseek-v4-pro
```

---

## Tool Filtering Strategy

### Meta-Tool Denylist (always removed)

These tools cause DeepSeek to take wrong shortcuts instead of calling direct tools:

- `spawn_agent`, `send_input`, `wait_agent`, `close_agent`, `resume_agent`
- `list_mcp_resources`, `list_mcp_resource_templates`, `read_mcp_resource`
- `tool_suggest`, `view_image`

### Domain Detection

The proxy scans the user's message for keywords to detect intent:

| Domain | Keywords |
|--------|----------|
| gmail | email, mail, inbox, message, thread, draft, forward |
| github | repo, pull request, pr, issue, commit, branch, merge |
| posthog | analytics, event, funnel, cohort, feature flag, dashboard |
| google_calendar | calendar, meeting, schedule, availability, invite |
| todoist | task, todo, project, reminder, deadline |

### Budget Allocation

1. **Core tools** (always): `exec_command`, `write_stdin`, `update_plan`, `request_user_input`
2. **Active domains** (keyword-matched): full allocation (e.g., all 21 Gmail tools for email queries)
3. **Inactive domains**: small fallback (6 tools each, highest-scored)
4. **Cap**: 128 total

---

## Verified Working

After all fixes, a test with `codex --profile deepseek-v4-pro`:

**Prompt**: "Check my Gmail inbox"

**Result**: DeepSeek called:
1. `gmail_list_labels` — retrieved inbox stats (17,724 messages, 13,926 unread)
2. `gmail_search_emails` — fetched 20 most recent emails
3. Returned formatted summary with sender, subject, and snippets

---

## Known Limitations

| Limitation | Details |
|------------|---------|
| **tool_search disabled** | Codex's built-in tool search crashes with non-native providers (GitHub #20574). The proxy's filter is a better solution anyway. |
| **Models endpoint metadata** | Codex logs `Model metadata for deepseek-v4-pro not found` — harmless, uses fallback metadata. |
| **browser-use plugin** | Requires OpenAI's `node_repl` backend + vision. Won't work through DeepSeek. |
| **computer-use plugin** | Needs multimodal (screenshot) support. DeepSeek V4 Pro may not handle image inputs. |
| **DSML leakage** | DeepSeek V4 occasionally emits tool calls as plain text. The proxy has recovery logic but it's not 100%. |
| **No streaming token counts** | DeepSeek's streaming doesn't report token usage the same way; Codex shows 0 for usage stats. |

---

## Debugging

### Proxy logs (stderr)

```bash
# Watch proxy activity
tail -f /tmp/proxy-stderr.log
```

Key log lines:
- `[proxy] Tool filter: 348 -> 114` — filtering is working
- `[proxy] recovered N tool call(s) from plain text` — DSML/plain-text recovery activated
- `[proxy] upstream HTTP 4xx` — DeepSeek API error

### Codex JSONL stream

```bash
codex --profile deepseek-v4-pro exec --skip-git-repo-check --json "your prompt" > output.jsonl
```

Parse with:
```bash
cat output.jsonl | python3 -c "
import sys, json
for line in sys.stdin:
    evt = json.loads(line.strip())
    item = evt.get('item', {})
    if item.get('type') == 'agent_message':
        print(f'MSG: {item.get(\"text\",\"\")[:200]}')
    elif 'tool_call' in item.get('type',''):
        print(f'TOOL: {item.get(\"tool\",\"\")} args={json.dumps(item.get(\"arguments\",\"\"))[:200]}')
"
```

### Codex stderr

```bash
# Check for tool routing errors
codex --profile deepseek-v4-pro exec --json "prompt" 2>codex-stderr.log
grep ERROR codex-stderr.log
```

---

## Tools Used During Investigation

- **Claude Code (Opus 4.6)**: Primary investigator — read Codex source code, wrote proxy, iterated on fixes
- **Codex CLI (GPT-5.5)**: Consulted via `codex exec` for tool filtering strategy advice
- **gh CLI**: Searched Codex GitHub issues (#20574 tool_search bug, #1244 DSML leakage)
- **Codex source** (cloned to `/tmp/codex-cli/`): Read Rust source for `tools/router.rs`, `mcp_tool_exposure.rs`, `responses_api.rs`, `models.rs`
