"""Credential-free Codex client inside a private network/filesystem namespace.

Only a mounted Unix socket reaches the trusted trial controller. A loopback
HTTP server translates Codex's streaming transport into the controller's
durable Responses request; generated Python still runs through Trial.execute.
This file is standalone stdlib code so the client cannot import private data.
"""

from __future__ import annotations

import argparse
import base64
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import subprocess
import sys
import threading

MAX_BYTES = 64_000_000
NATIVE_ENCODED_LIMIT = None
SOCKET = "/bridge/controller.sock"

TOOLS = [
    {
        "name": "observe",
        "description": "View allowed video frames, respecting the causal reveal boundary.",
        "inputSchema": {
            "type": "object",
            "properties": {"frames": {"type": "array", "items": {"type": "integer"}}},
            "required": ["frames"],
            "additionalProperties": False,
        },
    },
    {
        "name": "execute",
        "description": "Execute a complete Python program reading AVB_INPUT/input.json and writing AVB_WORK/prediction.json and numeric arrays. Validate complete output without quality feedback.",
        "inputSchema": {
            "type": "object",
            "properties": {"code": {"type": "string"}},
            "required": ["code"],
            "additionalProperties": False,
        },
    },
    {
        "name": "view_files",
        "description": "View one to four PNG/JPEG previews produced by this trial.",
        "inputSchema": {
            "type": "object",
            "properties": {"paths": {"type": "array", "items": {"type": "string"}}},
            "required": ["paths"],
            "additionalProperties": False,
        },
    },
    {
        "name": "submit",
        "description": "Seal the complete validated prediction. The experiment ends on valid submission; no quality feedback is returned.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
]

if Path("/input/client.json").is_file() and json.loads(Path("/input/client.json").read_text()).get("native_workspace"):
    TOOLS = [
        {
            "name": "validate",
            "description": "Validate the complete prediction.json and referenced numeric arrays in /work. Returns only format and coverage errors, never ground truth or quality scores.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "name": "submit",
            "description": "Seal the complete valid prediction from /work and end this task. No quality feedback is returned.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    ]


def exchange(value, *, socket_path=SOCKET):
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"
    if len(raw) > MAX_BYTES:
        raise ValueError("Client message is too large")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(3610)
        conn.connect(socket_path)
        conn.sendall(raw)
        with conn.makefile("rb") as stream:
            reply = stream.readline(MAX_BYTES + 1)
    if len(reply) > MAX_BYTES or not reply.endswith(b"\n"):
        raise ValueError("Missing or oversized controller reply")
    result = json.loads(reply)
    if result.get("error"):
        raise RuntimeError(result["error"])
    return result["result"]


def response_events(raw):
    """Represent one already persisted JSON response as standard SSE events.

    Model items, IDs and usage are unmodified. No incremental delivery or
    upstream streaming performance is claimed by this buffered adapter.
    """
    sequence = 0

    def event(kind, **fields):
        nonlocal sequence
        row = {"type": kind, "sequence_number": sequence, **fields}
        sequence += 1
        return (
            "event: " + kind + "\ndata: " + json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n\n"
        ).encode()

    created = {**raw, "status": "in_progress", "output": [], "usage": None}
    yield event("response.created", response=created)
    for index, item in enumerate(raw.get("output", [])):
        initial = copy.deepcopy(item)
        initial["status"] = "in_progress"
        if initial.get("type") == "message":
            initial["content"] = []
        elif initial.get("type") in {"function_call", "custom_tool_call"}:
            initial["arguments" if initial["type"] == "function_call" else "input"] = ""
        yield event("response.output_item.added", output_index=index, item=initial)
        if item.get("type") == "message":
            for part_index, part in enumerate(item.get("content", [])):
                empty = {**part}
                if part.get("type") == "output_text":
                    empty["text"] = ""
                yield event(
                    "response.content_part.added",
                    item_id=item.get("id"),
                    output_index=index,
                    content_index=part_index,
                    part=empty,
                )
                if part.get("type") == "output_text":
                    yield event(
                        "response.output_text.delta",
                        item_id=item.get("id"),
                        output_index=index,
                        content_index=part_index,
                        delta=part.get("text", ""),
                    )
                    yield event(
                        "response.output_text.done",
                        item_id=item.get("id"),
                        output_index=index,
                        content_index=part_index,
                        text=part.get("text", ""),
                    )
                yield event(
                    "response.content_part.done",
                    item_id=item.get("id"),
                    output_index=index,
                    content_index=part_index,
                    part=part,
                )
        elif item.get("type") == "function_call":
            yield event(
                "response.function_call_arguments.delta",
                item_id=item.get("id"),
                output_index=index,
                delta=item.get("arguments", ""),
            )
            yield event(
                "response.function_call_arguments.done",
                item_id=item.get("id"),
                output_index=index,
                arguments=item.get("arguments", ""),
            )
        elif item.get("type") == "custom_tool_call":
            yield event(
                "response.custom_tool_call_input.delta",
                item_id=item.get("id"),
                output_index=index,
                delta=item.get("input", ""),
            )
            yield event(
                "response.custom_tool_call_input.done",
                item_id=item.get("id"),
                output_index=index,
                input=item.get("input", ""),
            )
        yield event("response.output_item.done", output_index=index, item=item)
    status = raw.get("status", "completed")
    kind = (
        "response.completed"
        if status == "completed"
        else "response.incomplete"
        if status == "incomplete"
        else "response.failed"
    )
    yield event(kind, response=raw)


class ResponseProxy(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_error(404, "No discovery or external endpoints in this trial")

    def do_POST(self):
        if self.path not in {"/responses", "/v1/responses"} or self.headers.get("Content-Encoding"):
            self.send_error(400, "Only uncompressed Responses requests are supported")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BYTES:
                raise ValueError("Invalid request length")
            request = json.loads(self.rfile.read(length))
            if (
                NATIVE_ENCODED_LIMIT is not None
                and len(json.dumps(request, separators=(",", ":")).encode()) > NATIVE_ENCODED_LIMIT
            ):
                print(
                    json.dumps(
                        {
                            "avb_local_context_admission": "rejected_before_provider",
                            "encoded_bytes": len(json.dumps(request, separators=(",", ":")).encode()),
                            "provider_dispatched": False,
                        }
                    ),
                    file=sys.stderr,
                    flush=True,
                )
                raw = {
                    "id": "local_context_admission",
                    "object": "response",
                    "status": "failed",
                    "error": {
                        "code": "context_length_exceeded",
                        "message": "Local encoded request capacity exceeded before any provider request.",
                    },
                }
            else:
                raw = exchange({"method": "model", "payload": request})
            body = b"".join(response_events(raw))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)
        except Exception as error:
            # Controller errors are bounded, credential-free classifications.
            self.send_error(409, str(error)[:240])


def mcp_result(result):
    plain = {k: v for k, v in result.items() if k != "images"}
    content = [{"type": "text", "text": json.dumps(plain, ensure_ascii=False, separators=(",", ":"))}]
    for item in result.get("images", []):
        data = item["image"]
        if not data.startswith("data:image/png;base64,"):
            raise ValueError("Only prepared PNG observations are accepted")
        encoded = data.partition(",")[2]
        base64.b64decode(encoded, validate=True)
        content.append(
            {"type": "text", "text": json.dumps({k: v for k, v in item.items() if k != "image"}, separators=(",", ":"))}
        )
        content.append({"type": "image", "data": encoded, "mimeType": "image/png"})
    return {"content": content, "isError": bool(result.get("tool_error"))}


def mcp_server():
    for line in sys.stdin.buffer:
        if len(line) > MAX_BYTES:
            raise ValueError("Oversized MCP request")
        request = json.loads(line)
        if "id" not in request:
            continue
        try:
            method = request.get("method")
            if method == "initialize":
                result = {
                    "protocolVersion": request.get("params", {}).get("protocolVersion", "2024-11-05"),
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "avb", "version": "1"},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                params = request["params"]
                if params.get("name") not in {x["name"] for x in TOOLS}:
                    raise ValueError("Unknown video tool")
                result = mcp_result(
                    exchange({"method": "tool", "name": params["name"], "arguments": params.get("arguments", {})})
                )
            else:
                raise ValueError("Unsupported MCP method")
            reply = {"jsonrpc": "2.0", "id": request["id"], "result": result}
        except Exception as error:
            reply = {"jsonrpc": "2.0", "id": request["id"], "error": {"code": -32603, "message": str(error)[:400]}}
        print(json.dumps(reply, ensure_ascii=False, separators=(",", ":")), flush=True)


def launch():
    global NATIVE_ENCODED_LIMIT
    settings = json.loads(Path("/input/client.json").read_text())
    NATIVE_ENCODED_LIMIT = 20 * 2**20 if settings.get("native_workspace") else None
    server = ThreadingHTTPServer(("127.0.0.1", 0), ResponseProxy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    model = settings["model_alias"]
    config = f"""model = {json.dumps(model)}
model_provider = "avb"
model_reasoning_effort = "high"
model_auto_compact_token_limit = 1000000000
model_context_window = 1000000000
web_search = "disabled"
approval_policy = "never"
cli_auth_credentials_store = "file"
suppress_unstable_features_warning = true
[analytics]
enabled = false
[agents]
enabled = false
[features]
shell_tool = false
unified_exec = false
view_image = false
multi_agent_v2 = false
apps = false
plugins = false
memories = false
skip_host_skill_discovery = true
enable_request_compression = false
unbounded_connection_retries = false
[model_providers.avb]
name = "AVB metered Responses bridge"
base_url = "http://127.0.0.1:{port}/v1"
wire_api = "responses"
requires_openai_auth = false
supports_websockets = false
request_max_retries = 0
stream_max_retries = 0
stream_idle_timeout_ms = 950000
[mcp_servers.avb]
command = "/usr/bin/python3"
args = ["-I", "-B", "/avb-client.py", "mcp"]
required = true
default_tools_approval_mode = "approve"
tool_timeout_sec = 3605
"""
    target = Path("/home/agent/.codex/config.toml")
    if settings.get("native_workspace"):
        config = (
            config.replace("shell_tool = false", "shell_tool = true")
            .replace("unified_exec = false", "unified_exec = true")
            .replace("view_image = false", "view_image = true")
            .replace("model_auto_compact_token_limit = 1000000000", "model_auto_compact_token_limit = 16000")
            .replace("model_context_window = 1000000000", "model_context_window = 180000")
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(config)
    argv = [
        "/codex",
        "-a",
        "never",
        "exec",
        "--sandbox",
        "read-only",
        "--ephemeral",
        "--skip-git-repo-check",
        "--ignore-rules",
        "--cd",
        "/work",
        "--json",
    ]
    if settings.get("native_workspace"):
        # The enclosing namespace exposes only /work, private HOME, and legal
        # read-only input. Native tools need write/exec inside that boundary.
        argv[argv.index("read-only")] = "danger-full-access"
    for path in sorted(Path("/input").glob("initial-*.png")):
        argv += ["--image", str(path)]
    argv += ["-"]
    try:
        result = subprocess.run(argv, input=Path("/input/prompt.txt").read_bytes(), check=False)
        raise SystemExit(result.returncode)
    finally:
        server.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["launch", "mcp"])
    args = parser.parse_args()
    mcp_server() if args.mode == "mcp" else launch()
