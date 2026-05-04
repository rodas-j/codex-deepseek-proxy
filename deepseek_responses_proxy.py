#!/usr/bin/env python3
"""
Local bridge for Codex -> Responses API -> DeepSeek Chat Completions.

Codex 0.125+ no longer supports `wire_api = "chat"` for custom providers.
DeepSeek's official API is OpenAI-compatible Chat Completions, so this bridge
implements the subset of the Responses streaming API Codex needs and forwards
requests to https://api.deepseek.com/chat/completions.

Handles known DeepSeek V4 issues:
- Intermittent tool calls emitted as plain text in content (issue #1244)
- DSML format leakage (<｜DSML｜tool_calls> markup in content)
- Namespaced plugin tool names (mcp__server__tool)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import uuid
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


CONVERSATIONS: dict[str, list[dict[str, Any]]] = {}
UPSTREAM_URL = os.environ.get("DEEPSEEK_API_URL", "https://api.deepseek.com/chat/completions")

# Regex to detect tool calls leaked as plain text in content.
# DeepSeek V4 sometimes outputs JSON like: {"name": "tool_name", "arguments": {...}}
# or a markdown code block with the function call.
PLAIN_TEXT_TOOL_CALL_RE = re.compile(
    r'(?:```(?:json)?\s*)?'
    r'\{\s*"(?:name|function)":\s*"([^"]+)"'
    r'[^}]*"arguments":\s*(\{[^}]*(?:\{[^}]*\}[^}]*)*\})'
    r'[^}]*\}'
    r'(?:\s*```)?',
    re.DOTALL,
)

# DSML format: <｜DSML｜tool_calls> blocks
DSML_TOOL_CALL_RE = re.compile(
    r'<\uff5cDSML\uff5cinvoke\s+name="([^"]+)">\s*'
    r'<\uff5cDSML\uff5cparameter\s+name="([^"]+)">(.*?)</\uff5cDSML\uff5cparameter>'
    r'.*?</\uff5cDSML\uff5cinvoke>',
    re.DOTALL,
)

# Alternative DSML: full block wrapper
DSML_BLOCK_RE = re.compile(
    r'<\uff5cDSML\uff5ctool_calls>(.*?)</\uff5cDSML\uff5ctool_calls>',
    re.DOTALL,
)

# Max number of conversations to keep in memory
MAX_CONVERSATIONS = 50

# DeepSeek tool limit
MAX_TOOLS = 128

# Meta-tools to REMOVE — DeepSeek uses these as wrong shortcuts
META_TOOL_DENYLIST = {
    "spawn_agent",
    "send_input",
    "wait_agent",
    "close_agent",
    "resume_agent",
    "list_mcp_resources",
    "list_mcp_resource_templates",
    "read_mcp_resource",
    "tool_suggest",
    "view_image",
}

# Core local tools always included
CORE_ALLOWLIST = {
    "exec_command",
    "write_stdin",
    "update_plan",
    "request_user_input",
}

# Domain keywords for intent detection
DOMAIN_KEYWORDS: dict[str, list[str]] = {
    "gmail": [
        "gmail", "email", "emails", "mail", "inbox", "message", "thread",
        "sender", "recipient", "reply", "forward", "archive", "label", "draft",
    ],
    "github": [
        "github", "repo", "repository", "pull request", "pr", "issue",
        "commit", "branch", "review", "ci", "actions", "merge",
    ],
    "posthog": [
        "posthog", "analytics", "event", "events", "funnel", "cohort",
        "session", "feature flag", "experiment", "insight", "dashboard",
    ],
    "google_calendar": [
        "calendar", "meeting", "schedule", "availability",
        "free time", "appointment", "invite", "rsvp",
    ],
    "todoist": [
        "todoist", "task", "tasks", "todo", "reminder", "deadline", "project",
    ],
    "vercel": [
        "vercel", "deploy", "deployment", "preview",
    ],
    "computer_use": [
        "click", "screenshot", "screen", "mouse", "computer use", "browser",
    ],
}

# Domain tool name prefixes
DOMAIN_PREFIXES: dict[str, list[str]] = {
    "gmail": ["mcp__codex_apps__gmail___"],
    "github": ["mcp__codex_apps__github___"],
    "posthog": ["mcp__posthog__"],
    "google_calendar": ["mcp__codex_apps__google_calendar___"],
    "todoist": ["mcp__codex_apps__todoist___"],
    "vercel": ["mcp__codex_apps__vercel___"],
    "computer_use": ["mcp__computer_use__"],
    "zillow": ["mcp__codex_apps__zillow___"],
    "doordash": ["mcp__codex_apps__doordash___"],
    "instacart": ["mcp__codex_apps__instacart___"],
    "uber": ["mcp__codex_apps__uber___"],
    "clay": ["mcp__codex_apps__clay___"],
    "apollo": ["mcp__apollo__"],
}

# Per-domain caps when domain is active
DOMAIN_CAPS: dict[str, int] = {
    "gmail": 21,       # all Gmail tools
    "github": 40,
    "posthog": 40,
    "google_calendar": 12,
    "todoist": 24,
    "vercel": 12,
    "computer_use": 10,
    "core": 10,
    "other": 12,
}

# Tool importance hints for scoring
IMPORTANT_TOOL_HINTS = ["search", "get", "list", "fetch", "read", "create", "send"]


def _tool_name(tool: dict[str, Any]) -> str:
    if "function" in tool and isinstance(tool["function"], dict):
        return tool["function"].get("name", "")
    return tool.get("name", "")


def _recent_user_text(messages: list[dict[str, Any]]) -> str:
    chunks: list[str] = []
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                chunks.append(content)
            if len(chunks) >= 4:
                break
        elif msg.get("role") == "system" and not chunks:
            content = msg.get("content", "")
            if isinstance(content, str):
                chunks.append(content)
    return "\n".join(reversed(chunks)).lower()


def _classify_tool(name: str) -> str:
    lowered = name.lower()
    for domain, prefixes in DOMAIN_PREFIXES.items():
        if any(lowered.startswith(p.lower()) for p in prefixes):
            return domain
    if name in CORE_ALLOWLIST:
        return "core"
    return "other"


def _infer_domains(text: str) -> list[str]:
    scores: dict[str, int] = {}
    for domain, keywords in DOMAIN_KEYWORDS.items():
        score = 0
        for kw in keywords:
            if kw in text:
                score += 3 if " " in kw else 1
        if score:
            scores[domain] = score
    return [d for d, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]


def _score_tool(tool: dict[str, Any], active_domains: list[str]) -> int:
    name = _tool_name(tool)
    lowered = name.lower()
    domain = _classify_tool(name)

    score = 0
    if name in CORE_ALLOWLIST:
        score += 100
    if domain in active_domains:
        score += 80 - (active_domains.index(domain) * 10)
    for hint in IMPORTANT_TOOL_HINTS:
        if f"_{hint}" in lowered or f"__{hint}" in lowered or lowered.endswith(hint):
            score += 8
    if lowered.startswith("mcp__codex_apps__"):
        score += 12
    if domain == "gmail" and "search" in lowered:
        score += 20
    return score


def filter_tools_for_deepseek(
    chat_tools: list[dict[str, Any]],
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Filter tools to ≤128 for DeepSeek. Removes meta-tools, prioritizes by intent."""
    text = _recent_user_text(messages)
    active_domains = _infer_domains(text)

    # Remove denied meta-tools
    filtered: list[dict[str, Any]] = []
    denied_count = 0
    for tool in chat_tools:
        name = _tool_name(tool)
        if name in META_TOOL_DENYLIST:
            denied_count += 1
            continue
        filtered.append(tool)

    if len(filtered) <= MAX_TOOLS:
        print(
            f"[proxy] Tool filter: {len(chat_tools)} -> {len(filtered)} "
            f"(denied {denied_count} meta-tools, domains={active_domains})",
            file=sys.stderr, flush=True,
        )
        return filtered

    # Bucket by domain
    from collections import defaultdict
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for tool in filtered:
        buckets[_classify_tool(_tool_name(tool))].append(tool)

    # Sort each bucket by relevance score
    for domain in buckets:
        buckets[domain].sort(key=lambda t: _score_tool(t, active_domains), reverse=True)

    selected: list[dict[str, Any]] = []

    def add_from(domain: str, cap: int) -> None:
        for tool in buckets.get(domain, [])[:cap]:
            if len(selected) >= MAX_TOOLS:
                return
            selected.append(tool)

    # 1. Core tools first
    add_from("core", DOMAIN_CAPS.get("core", 10))

    # 2. Active intent-matched domains
    for domain in active_domains:
        add_from(domain, DOMAIN_CAPS.get(domain, 24))

    # 3. Small fallback from inactive known domains
    for domain in DOMAIN_PREFIXES:
        if domain not in active_domains:
            add_from(domain, min(6, DOMAIN_CAPS.get(domain, 6)))

    # 4. Other/miscellaneous
    add_from("other", DOMAIN_CAPS.get("other", 12))

    # Deduplicate
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for tool in selected:
        name = _tool_name(tool)
        if name not in seen:
            seen.add(name)
            deduped.append(tool)

    result = deduped[:MAX_TOOLS]
    print(
        f"[proxy] Tool filter: {len(chat_tools)} -> {len(result)} "
        f"(denied {denied_count} meta-tools, active_domains={active_domains}, "
        f"buckets={{{', '.join(f'{k}:{len(v)}' for k,v in buckets.items())}}})",
        file=sys.stderr, flush=True,
    )
    return result


def now() -> int:
    return int(time.time())


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def keychain_api_key() -> str | None:
    service = os.environ.get("DEEPSEEK_KEYCHAIN_SERVICE", "codex-deepseek-api-key")
    try:
        result = subprocess.run(
            ["security", "find-generic-password", "-a", os.environ.get("USER", ""), "-s", service, "-w"],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except Exception:
        return None
    key = result.stdout.strip()
    return key or None


def get_api_key() -> str:
    key = os.environ.get("DEEPSEEK_API_KEY") or keychain_api_key()
    if not key:
        raise RuntimeError(
            "Missing DeepSeek API key. Set DEEPSEEK_API_KEY or add a macOS Keychain "
            "generic password named codex-deepseek-api-key."
        )
    return key


def content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces: list[str] = []
        for part in content:
            if isinstance(part, str):
                pieces.append(part)
            elif isinstance(part, dict):
                text = part.get("text") or part.get("content") or part.get("output_text")
                if text:
                    pieces.append(str(text))
        return "\n".join(pieces)
    return str(content)


def response_input_to_messages(input_value: Any) -> list[dict[str, Any]]:
    if isinstance(input_value, str):
        return [{"role": "user", "content": input_value}]

    messages: list[dict[str, Any]] = []
    if not isinstance(input_value, list):
        return messages

    for item in input_value:
        if not isinstance(item, dict):
            continue

        item_type = item.get("type")
        if item_type == "message" or (item_type is None and "role" in item):
            role = item.get("role", "user")
            if role == "developer":
                role = "system"
            if role in {"system", "user", "assistant"}:
                messages.append({"role": role, "content": content_text(item.get("content"))})
            continue

        if item_type == "function_call_output":
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": item.get("call_id") or item.get("id") or new_id("call"),
                    "content": content_text(item.get("output")),
                }
            )
            continue

        if item_type == "function_call":
            call_id = item.get("call_id") or item.get("id") or new_id("call")
            name = item.get("name", "")
            namespace = item.get("namespace")
            if namespace and name and not name.startswith(f"{namespace}__"):
                name = f"{namespace}__{name}"
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": item.get("arguments", "{}"),
                            },
                        }
                    ],
                }
            )

    return messages


def response_tools_to_chat_tools(tools: Any, namespace_map: dict[str, str] | None = None) -> list[dict[str, Any]]:
    """Convert Responses API tools to Chat Completions tools format.

    Handles both standard function tools and namespaced tools (plugins/MCP).
    If namespace_map is provided, it will be populated with {flattened_name: namespace_name}
    for tools that came from a namespace group.
    """
    if not isinstance(tools, list):
        return []

    def object_schema(schema: Any) -> dict[str, Any]:
        if not isinstance(schema, dict):
            return {"type": "object", "properties": {}}
        if schema.get("type") != "object":
            schema = dict(schema)
            schema["type"] = "object"
            schema.setdefault("properties", {})
        return schema

    converted: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue

        # Handle namespace tools (Codex plugins/MCP)
        if tool.get("type") == "namespace":
            namespace_name = tool.get("name", "")
            namespace_tools = tool.get("tools") or []
            for ns_tool in namespace_tools:
                if not isinstance(ns_tool, dict):
                    continue
                # Codex sends namespace tools as {type:"function", name:"...", parameters:{...}}
                # NOT as {type:"function", function:{name:"...", parameters:{...}}}
                if ns_tool.get("type") == "function" and isinstance(ns_tool.get("function"), dict):
                    inner = ns_tool["function"]
                elif ns_tool.get("type") == "function" and "name" in ns_tool:
                    inner = ns_tool  # flat format
                else:
                    inner = ns_tool
                if not inner or not inner.get("name"):
                    continue
                # Flatten namespace: namespace__tool_name
                inner_name = inner.get("name", "")
                full_name = f"{namespace_name}__{inner_name}" if namespace_name else inner_name
                if namespace_map is not None and namespace_name:
                    namespace_map[full_name] = namespace_name
                desc = inner.get("description", "")
                # Truncate very long descriptions to help DeepSeek
                if len(desc) > 1000:
                    desc = desc[:997] + "..."
                converted.append(
                    {
                        "type": "function",
                        "function": {
                            "name": full_name,
                            "description": desc,
                            "parameters": object_schema(inner.get("parameters") or inner.get("input_schema")),
                        },
                    }
                )
            continue

        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            function = dict(tool["function"])
            function["parameters"] = object_schema(function.get("parameters"))
            # Truncate long descriptions
            if len(function.get("description", "")) > 1000:
                function["description"] = function["description"][:997] + "..."
            converted.append({"type": "function", "function": function})
            continue

        if tool.get("type") in {"function", "custom"} or "name" in tool:
            desc = tool.get("description", "")
            if len(desc) > 1000:
                desc = desc[:997] + "..."
            converted.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.get("name", ""),
                        "description": desc,
                        "parameters": object_schema(tool.get("parameters") or tool.get("input_schema")),
                    },
                }
            )
    return converted


DSML_INVOKE_RE = re.compile(
    r'<\uff5cDSML\uff5cinvoke\s+name="([^"]+)">(.*?)</\uff5cDSML\uff5cinvoke>',
    re.DOTALL,
)
DSML_PARAM_RE = re.compile(
    r'<\uff5cDSML\uff5cparameter\s+name="([^"]+)">(.*?)</\uff5cDSML\uff5cparameter>',
    re.DOTALL,
)


def _parse_dsml_invocations(text: str) -> list[dict[str, Any]]:
    """Parse DSML invoke blocks into tool call dicts with all parameters."""
    results: list[dict[str, Any]] = []
    for invoke_match in DSML_INVOKE_RE.finditer(text):
        name = invoke_match.group(1)
        body = invoke_match.group(2)
        params: dict[str, Any] = {}
        for param_match in DSML_PARAM_RE.finditer(body):
            param_name = param_match.group(1)
            param_value = param_match.group(2)
            try:
                params[param_name] = json.loads(param_value)
            except (json.JSONDecodeError, ValueError):
                params[param_name] = param_value
        results.append({"name": name, "arguments": json.dumps(params)})
    return results


def extract_tool_calls_from_text(text: str, available_tool_names: set[str]) -> list[dict[str, Any]]:
    """Attempt to extract tool calls that DeepSeek leaked into plain text content.

    Returns a list of tool call dicts if found, empty list otherwise.
    """
    extracted: list[dict[str, Any]] = []

    # Try DSML block format first
    dsml_block = DSML_BLOCK_RE.search(text)
    if dsml_block:
        inner = dsml_block.group(1)
        extracted.extend(_parse_dsml_invocations(inner))

    # Try individual DSML invocations outside a block
    if not extracted:
        extracted.extend(_parse_dsml_invocations(text))

    # Try JSON-formatted tool calls in text
    if not extracted:
        # Look for a JSON array of tool calls
        try:
            # Sometimes DeepSeek wraps in ```json ... ```
            cleaned = re.sub(r'^```(?:json)?\s*|\s*```$', '', text.strip())
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict) and "name" in parsed:
                parsed = [parsed]
            if isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, dict) and "name" in item:
                        name = item["name"]
                        args = item.get("arguments") or item.get("parameters") or {}
                        if isinstance(args, dict):
                            args = json.dumps(args)
                        elif not isinstance(args, str):
                            args = json.dumps(args)
                        extracted.append({"name": name, "arguments": args})
        except (json.JSONDecodeError, ValueError):
            pass

    # Try regex matching for individual calls
    if not extracted:
        for match in PLAIN_TEXT_TOOL_CALL_RE.finditer(text):
            name = match.group(1)
            args_str = match.group(2)
            try:
                json.loads(args_str)  # validate
                extracted.append({"name": name, "arguments": args_str})
            except (json.JSONDecodeError, ValueError):
                continue

    # Only return extracted calls if the names match known tools
    if extracted and available_tool_names:
        valid = [tc for tc in extracted if tc["name"] in available_tool_names]
        if valid:
            return valid
        # If none match exactly, still return them (model may have gotten name right)
        # but log a warning
        names_found = [tc["name"] for tc in extracted]
        print(f"[proxy] extracted tool calls with unrecognized names: {names_found}", file=sys.stderr, flush=True)

    return extracted


def response_stub(response_id: str, model: str, status: str, output: list[dict[str, Any]]) -> dict[str, Any]:
    output_text = "\n".join(
        content_text(item.get("content"))
        for item in output
        if item.get("type") == "message" and content_text(item.get("content"))
    )
    return {
        "id": response_id,
        "object": "response",
        "created_at": now(),
        "status": status,
        "model": model,
        "output": output,
        "output_text": output_text,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }


class DeepSeekResponsesHandler(BaseHTTPRequestHandler):
    server_version = "DeepSeekResponsesProxy/0.2"

    def setup(self) -> None:
        super().setup()
        self.sequence_number = 0

    def handle(self) -> None:
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("content-length", "0"))
        raw = self.rfile.read(length)
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8"))

    def send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_sse_event(self, event_type: str, payload: dict[str, Any]) -> None:
        self.sequence_number += 1
        payload.setdefault("type", event_type)
        payload.setdefault("sequence_number", self.sequence_number)
        data = json.dumps(payload, separators=(",", ":"))
        self.wfile.write(f"event: {event_type}\n".encode("utf-8"))
        self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
        self.wfile.flush()

    def do_GET(self) -> None:
        if self.path in {"/health", "/v1/health"}:
            self.send_json(200, {"ok": True})
            return
        if self.path.startswith("/v1/models") or self.path == "/models":
            models_list = [
                {
                    "id": "deepseek-v4-pro",
                    "object": "model",
                    "created": 0,
                    "owned_by": "deepseek",
                },
                {
                    "id": "deepseek-v4-flash",
                    "object": "model",
                    "created": 0,
                    "owned_by": "deepseek",
                },
            ]
            self.send_json(
                200,
                {
                    "object": "list",
                    "data": models_list,
                    "models": models_list,
                },
            )
            return
        self.send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:
        if not (self.path.endswith("/responses") or self.path == "/responses"):
            self.send_json(404, {"error": "not_found", "path": self.path})
            return

        try:
            request_payload = self.read_json()
            self.handle_response(request_payload)
        except Exception as exc:
            import traceback
            traceback.print_exc(file=sys.stderr)
            self.send_json(500, {"error": str(exc)})

    def handle_response(self, request_payload: dict[str, Any]) -> None:
        model = request_payload.get("model") or os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-pro")
        response_id = new_id("resp")

        # Log tools on first request for debugging
        if not hasattr(self.server, '_logged_tools'):
            self.server._logged_tools = True
            raw_tools = request_payload.get("tools", [])
            tool_names = []
            for t in raw_tools:
                if isinstance(t, dict):
                    if t.get("type") == "function" and isinstance(t.get("function"), dict):
                        tool_names.append(t["function"].get("name", "?"))
                    elif t.get("type") == "namespace":
                        ns = t.get("name", "?")
                        for st in t.get("tools", []):
                            if isinstance(st, dict):
                                inner = st.get("function", st)
                                tool_names.append(f"{ns}__{inner.get('name', '?')}")
                    elif "name" in t:
                        tool_names.append(t["name"])
            gmail_tools = [n for n in tool_names if "gmail" in n.lower()]
            print(
                f"[proxy] First request tools: total={len(tool_names)}, gmail={len(gmail_tools)}",
                file=sys.stderr,
                flush=True,
            )
            if os.environ.get("DEEPSEEK_DEBUG_TOOLS", "").strip().lower() in {"1", "true", "yes"}:
                print(f"[proxy] Tool names: {tool_names}", file=sys.stderr, flush=True)
                print(f"[proxy] Gmail tools: {gmail_tools}", file=sys.stderr, flush=True)

        messages: list[dict[str, Any]] = []
        previous_response_id = request_payload.get("previous_response_id")
        if previous_response_id and previous_response_id in CONVERSATIONS:
            messages.extend(CONVERSATIONS[previous_response_id])

        instructions = request_payload.get("instructions")
        if instructions and not messages:
            messages.append({"role": "system", "content": content_text(instructions)})

        messages.extend(response_input_to_messages(request_payload.get("input")))

        # Convert tools and track available names for plain-text extraction
        raw_tools = request_payload.get("tools") or []
        namespace_map: dict[str, str] = {}  # flattened_name -> namespace
        chat_tools = response_tools_to_chat_tools(raw_tools, namespace_map)
        if not hasattr(self.server, '_logged_tool_format'):
            self.server._logged_tool_format = True
            print(f"[proxy] response_tools_to_chat_tools: {len(raw_tools)} raw -> {len(chat_tools)} chat, {len(namespace_map)} namespaced", file=sys.stderr, flush=True)
        available_tool_names: set[str] = set()
        for tool in chat_tools:
            if isinstance(tool, dict) and "function" in tool:
                available_tool_names.add(tool["function"].get("name", ""))

        upstream_payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
        }

        max_tokens = request_payload.get("max_output_tokens") or os.environ.get("DEEPSEEK_MAX_TOKENS")
        if max_tokens:
            upstream_payload["max_tokens"] = int(max_tokens)

        thinking = os.environ.get("DEEPSEEK_THINKING", "disabled").strip().lower()
        if thinking in {"enabled", "disabled"}:
            upstream_payload["thinking"] = {"type": thinking}

        reasoning_effort = os.environ.get("DEEPSEEK_REASONING_EFFORT")
        if reasoning_effort:
            upstream_payload["reasoning_effort"] = reasoning_effort

        if chat_tools:
            chat_tools = filter_tools_for_deepseek(chat_tools, messages)
            upstream_payload["tools"] = chat_tools
            upstream_payload["tool_choice"] = "auto"
            # Update available_tool_names after filtering
            available_tool_names = {
                tool["function"]["name"]
                for tool in chat_tools
                if isinstance(tool, dict) and "function" in tool
            }
            # Add system hint to use direct tools
            direct_tools = [n for n in available_tool_names if n.startswith("mcp__codex_apps__")]
            if direct_tools and messages:
                hint = (
                    "IMPORTANT: Use the available function tools directly. "
                    "Do NOT call spawn_agent, read_mcp_resource, or list_mcp_resources. "
                    "Call tools like mcp__codex_apps__gmail___search_emails directly."
                )
                # Prepend as system message if not already hinted
                if not any(
                    "Use the available function tools directly" in (m.get("content") or "")
                    for m in messages if m.get("role") == "system"
                ):
                    messages.insert(0, {"role": "system", "content": hint})

        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("cache-control", "no-cache")
        self.send_header("connection", "keep-alive")
        self.end_headers()

        self.send_sse_event(
            "response.created",
            {"response": response_stub(response_id, model, "in_progress", [])},
        )

        output_items = self.stream_deepseek(response_id, model, upstream_payload, available_tool_names, namespace_map)

        # Evict old conversations if we have too many
        if len(CONVERSATIONS) > MAX_CONVERSATIONS:
            oldest_keys = list(CONVERSATIONS.keys())[: len(CONVERSATIONS) - MAX_CONVERSATIONS]
            for k in oldest_keys:
                del CONVERSATIONS[k]

        CONVERSATIONS[response_id] = messages + self.output_items_to_chat_messages(output_items)
        self.send_sse_event(
            "response.completed",
            {"response": response_stub(response_id, model, "completed", output_items)},
        )
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def stream_deepseek(
        self,
        response_id: str,
        model: str,
        payload: dict[str, Any],
        available_tool_names: set[str],
        namespace_map: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        request = urllib.request.Request(
            UPSTREAM_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "content-type": "application/json",
                "authorization": f"Bearer {get_api_key()}",
            },
            method="POST",
        )

        output_items: list[dict[str, Any]] = []
        text_item_id: str | None = None
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_items: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None

        try:
            upstream = urllib.request.urlopen(request, timeout=300)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            print(f"[proxy] upstream HTTP {exc.code}: {body[:2000]}", file=sys.stderr, flush=True)
            self.send_sse_event(
                "response.failed",
                {
                    "response": response_stub(response_id, model, "failed", []),
                    "error": {"code": str(exc.code), "message": body},
                },
            )
            return []

        for raw in upstream:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue

            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta") or {}

            # Track finish reason
            fr = choice.get("finish_reason")
            if fr:
                finish_reason = fr

            content = delta.get("content")
            reasoning_content = delta.get("reasoning_content")
            if reasoning_content:
                reasoning_parts.append(reasoning_content)
            if content:
                if text_item_id is None:
                    text_item_id = new_id("msg")
                    item = {
                        "id": text_item_id,
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [],
                    }
                    self.send_sse_event("response.output_item.added", {"output_index": len(output_items), "item": item})
                    self.send_sse_event(
                        "response.content_part.added",
                        {
                            "item_id": text_item_id,
                            "output_index": len(output_items),
                            "content_index": 0,
                            "part": {"type": "output_text", "text": "", "annotations": []},
                        },
                    )
                text_parts.append(content)
                self.send_sse_event(
                    "response.output_text.delta",
                    {
                        "item_id": text_item_id,
                        "output_index": len(output_items),
                        "content_index": 0,
                        "delta": content,
                    },
                )

            for tool_delta in delta.get("tool_calls") or []:
                index = int(tool_delta.get("index", 0))
                tool_item = tool_items.get(index)
                if tool_item is None:
                    function_delta = tool_delta.get("function") or {}
                    call_id = tool_delta.get("id") or new_id("call")
                    tool_item = {
                        "id": new_id("fc"),
                        "type": "function_call",
                        "status": "in_progress",
                        "call_id": call_id,
                        "name": function_delta.get("name", ""),
                        "arguments": "",
                    }
                    tool_items[index] = tool_item
                    self.send_sse_event(
                        "response.output_item.added",
                        {"output_index": len(output_items) + len(tool_items) - 1, "item": tool_item},
                    )

                function_delta = tool_delta.get("function") or {}
                if function_delta.get("name"):
                    tool_item["name"] = function_delta["name"]
                if function_delta.get("arguments"):
                    tool_item["arguments"] += function_delta["arguments"]
                    self.send_sse_event(
                        "response.function_call_arguments.delta",
                        {
                            "item_id": tool_item["id"],
                            "output_index": len(output_items) + index,
                            "delta": function_delta["arguments"],
                        },
                    )

        # --- Post-stream processing ---

        # Check if DeepSeek leaked tool calls into text content
        # This happens when finish_reason is "stop" but the content contains tool call syntax
        full_text = "".join(text_parts)
        extracted_from_text: list[dict[str, Any]] = []

        if full_text and not tool_items and available_tool_names:
            # Only try extraction if we got no proper tool_calls AND tools were available
            extracted_from_text = extract_tool_calls_from_text(full_text, available_tool_names)
            if extracted_from_text:
                print(
                    f"[proxy] recovered {len(extracted_from_text)} tool call(s) from plain text "
                    f"(finish_reason={finish_reason})",
                    file=sys.stderr,
                    flush=True,
                )
                # Cancel the text message — it was actually a tool call
                text_parts = []
                text_item_id = None

        # Also check if text content has DSML markers that should be stripped
        # even when we DO have tool_items (partial leakage)
        if full_text and tool_items:
            # Strip any DSML artifacts from text
            cleaned = DSML_BLOCK_RE.sub("", full_text)
            cleaned = DSML_TOOL_CALL_RE.sub("", cleaned)
            cleaned = cleaned.strip()
            if cleaned != full_text:
                text_parts = [cleaned] if cleaned else []
                if not cleaned:
                    text_item_id = None

        # Emit reasoning as text if no content was produced
        if text_item_id is None and reasoning_parts and not extracted_from_text and not tool_items:
            text_item_id = new_id("msg")
            text = "".join(reasoning_parts)
            output_index = len(output_items)
            added_item = {
                "id": text_item_id,
                "type": "message",
                "status": "in_progress",
                "role": "assistant",
                "content": [],
            }
            self.send_sse_event("response.output_item.added", {"output_index": output_index, "item": added_item})
            self.send_sse_event(
                "response.content_part.added",
                {
                    "item_id": text_item_id,
                    "output_index": output_index,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": []},
                },
            )
            self.send_sse_event(
                "response.output_text.delta",
                {"item_id": text_item_id, "output_index": output_index, "content_index": 0, "delta": text},
            )
            text_parts.append(text)

        # Finalize text message item
        if text_item_id is not None and text_parts:
            text = "".join(text_parts)
            item = {
                "id": text_item_id,
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
            self.send_sse_event(
                "response.output_text.done",
                {"item_id": text_item_id, "output_index": len(output_items), "content_index": 0, "text": text},
            )
            self.send_sse_event(
                "response.content_part.done",
                {
                    "item_id": text_item_id,
                    "output_index": len(output_items),
                    "content_index": 0,
                    "part": {"type": "output_text", "text": text, "annotations": []},
                },
            )
            self.send_sse_event("response.output_item.done", {"output_index": len(output_items), "item": item})
            output_items.append(item)

        # Helper: split flattened name back into (namespace, tool_name) for Codex
        def split_namespace(flattened_name: str) -> tuple[str | None, str]:
            if namespace_map and flattened_name in namespace_map:
                ns = namespace_map[flattened_name]
                # Remove namespace prefix + "__" separator to get inner name
                prefix = f"{ns}__"
                if flattened_name.startswith(prefix):
                    return ns, flattened_name[len(prefix):]
            return None, flattened_name

        # Emit proper tool call items (from delta.tool_calls)
        for index in sorted(tool_items):
            item = dict(tool_items[index])
            item["status"] = "completed"
            ns, inner_name = split_namespace(item.get("name", ""))
            if ns:
                item["namespace"] = ns
                item["name"] = inner_name
            self.send_sse_event(
                "response.function_call_arguments.done",
                {
                    "item_id": item["id"],
                    "output_index": len(output_items),
                    "arguments": item.get("arguments", ""),
                },
            )
            self.send_sse_event("response.output_item.done", {"output_index": len(output_items), "item": item})
            output_items.append(item)

        # Emit tool calls recovered from plain text
        for tc in extracted_from_text:
            call_id = new_id("call")
            ns, inner_name = split_namespace(tc["name"])
            item: dict[str, Any] = {
                "id": new_id("fc"),
                "type": "function_call",
                "status": "completed",
                "call_id": call_id,
                "name": inner_name,
                "arguments": tc["arguments"],
            }
            if ns:
                item["namespace"] = ns
            self.send_sse_event("response.output_item.added", {"output_index": len(output_items), "item": item})
            self.send_sse_event(
                "response.function_call_arguments.done",
                {
                    "item_id": item["id"],
                    "output_index": len(output_items),
                    "arguments": tc["arguments"],
                },
            )
            self.send_sse_event("response.output_item.done", {"output_index": len(output_items), "item": item})
            output_items.append(item)

        if not output_items:
            print(
                f"[proxy] warning: empty response (finish_reason={finish_reason}, "
                f"text_len={len(full_text)}, reasoning_len={len(''.join(reasoning_parts))})",
                file=sys.stderr,
                flush=True,
            )

        return output_items

    @staticmethod
    def output_items_to_chat_messages(output_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        tool_calls = []
        text_chunks = []

        for item in output_items:
            if item.get("type") == "message":
                text_chunks.append(content_text(item.get("content")))
            elif item.get("type") == "function_call":
                name = item.get("name", "")
                namespace = item.get("namespace")
                if namespace and name and not name.startswith(f"{namespace}__"):
                    name = f"{namespace}__{name}"
                tool_calls.append(
                    {
                        "id": item.get("call_id") or item.get("id"),
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": item.get("arguments", "{}"),
                        },
                    }
                )

        if text_chunks or tool_calls:
            msg: dict[str, Any] = {"role": "assistant"}
            content = "\n".join([chunk for chunk in text_chunks if chunk]) or None
            msg["content"] = content
            if tool_calls:
                msg["tool_calls"] = tool_calls
            # DeepSeek V4 requires reasoning_content on assistant messages
            # even when empty, otherwise the next request may fail validation.
            msg["reasoning_content"] = ""
            messages.append(msg)
        return messages


def main() -> None:
    parser = argparse.ArgumentParser(description="DeepSeek Responses API proxy for Codex CLI")
    parser.add_argument("--host", default=os.environ.get("DEEPSEEK_PROXY_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("DEEPSEEK_PROXY_PORT", "11435")))
    args = parser.parse_args()

    print(f"[proxy] DeepSeek Responses proxy v0.3", file=sys.stderr, flush=True)
    print(f"[proxy] Upstream: {UPSTREAM_URL}", file=sys.stderr, flush=True)
    print(f"[proxy] Features: plain-text tool call recovery, DSML parsing, namespace flattening, smart tool filtering (max {MAX_TOOLS})", file=sys.stderr, flush=True)

    server = ThreadingHTTPServer((args.host, args.port), DeepSeekResponsesHandler)
    print(f"[proxy] Listening on http://{args.host}:{args.port}/v1", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
