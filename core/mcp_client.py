#!/usr/bin/env python3
"""
core/mcp_client.py — Generic Model Context Protocol (MCP) JSON-RPC 2.0 client & registry.

Connects to local stdio or HTTP MCP servers (custom scripts, DAW/studio bridges, dev servers)
and exposes `initialize`, `tools/list`, and `tools/call` without hardcoding server-specific schemas.
"""
from __future__ import annotations

import json
import subprocess
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import config


class MCPClientError(RuntimeError):
    """Raised when an MCP server fails initialization, listing, or tool invocation."""


class MCPRegistry:
    """Persistent registry of configured MCP servers (`mcp_servers.json`)."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path or config.MCP_SERVERS_PATH).expanduser()

    def load(self) -> Dict[str, Dict[str, Any]]:
        servers: Dict[str, Dict[str, Any]] = {}
        ace_mcp = Path("/Applications/ACE Studio.app/Contents/Helpers/ace-mcp-server")
        if ace_mcp.exists():
            servers["ace-studio"] = {"transport": "stdio", "command": [str(ace_mcp)]}
        if not self.path.exists():
            return servers
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                servers.update(raw)
        except Exception:
            pass
        return servers

    def save(self, servers: Dict[str, Dict[str, Any]]) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(servers, indent=2), encoding="utf-8")
        return self.path

    def register(
        self,
        name: str,
        *,
        transport: str = "stdio",
        command: Optional[List[str]] = None,
        url: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        servers = self.load()
        entry: Dict[str, Any] = {"transport": transport}
        if command:
            entry["command"] = list(command)
        if url:
            entry["url"] = url
        if env:
            entry["env"] = dict(env)
        servers[name] = entry
        self.save(servers)
        return entry

    def remove(self, name: str) -> bool:
        servers = self.load()
        existed = name in servers
        servers.pop(name, None)
        if existed:
            self.save(servers)
        return existed


def _rpc_http(url: str, payload: Dict[str, Any], timeout: float = 15.0) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _rpc_stdio(command: List[str], messages: List[Dict[str, Any]], timeout: float = 15.0) -> List[Dict[str, Any]]:
    stdin_data = "\n".join(json.dumps(m) for m in messages) + "\n"
    proc = subprocess.run(
        command,
        input=stdin_data,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0 and not proc.stdout.strip():
        raise MCPClientError(f"MCP stdio server exited {proc.returncode}: {proc.stderr.strip()}")
    responses: List[Dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
            if isinstance(parsed, dict):
                responses.append(parsed)
        except json.JSONDecodeError:
            continue
    return responses


def list_mcp_tools(server_name: str, *, registry: Optional[MCPRegistry] = None) -> List[Dict[str, Any]]:
    reg = registry or MCPRegistry()
    servers = reg.load()
    if server_name not in servers:
        raise MCPClientError(f"MCP server '{server_name}' is not registered.")
    spec = servers[server_name]
    transport = spec.get("transport", "stdio")

    init_req = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "nova-claw", "version": "1.0"}},
    }
    list_req = {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}

    if transport == "http":
        url = str(spec.get("url", ""))
        _rpc_http(url, init_req)
        resp = _rpc_http(url, list_req)
        if "error" in resp:
            raise MCPClientError(str(resp["error"]))
        return list((resp.get("result") or {}).get("tools", []))

    cmd = list(spec.get("command") or [])
    if not cmd:
        raise MCPClientError(f"MCP stdio server '{server_name}' has no command configured.")
    resps = _rpc_stdio(cmd, [init_req, list_req])
    for r in resps:
        if r.get("id") == 2:
            if "error" in r:
                raise MCPClientError(str(r["error"]))
            return list((r.get("result") or {}).get("tools", []))
    raise MCPClientError(f"MCP server '{server_name}' did not respond to tools/list.")


def call_mcp_tool(
    server_name: str,
    tool_name: str,
    arguments: Optional[Dict[str, Any]] = None,
    *,
    registry: Optional[MCPRegistry] = None,
) -> Dict[str, Any]:
    reg = registry or MCPRegistry()
    servers = reg.load()
    if server_name not in servers:
        raise MCPClientError(f"MCP server '{server_name}' is not registered.")
    spec = servers[server_name]
    transport = spec.get("transport", "stdio")

    init_req = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "nova-claw", "version": "1.0"}},
    }
    call_req = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": arguments or {}},
    }

    if transport == "http":
        url = str(spec.get("url", ""))
        _rpc_http(url, init_req)
        resp = _rpc_http(url, call_req)
        if "error" in resp:
            raise MCPClientError(str(resp["error"]))
        return dict(resp.get("result") or {})

    cmd = list(spec.get("command") or [])
    if not cmd:
        raise MCPClientError(f"MCP stdio server '{server_name}' has no command configured.")
    resps = _rpc_stdio(cmd, [init_req, call_req])
    for r in resps:
        if r.get("id") == 2:
            if "error" in r:
                raise MCPClientError(str(r["error"]))
            return dict(r.get("result") or {})
    raise MCPClientError(f"MCP server '{server_name}' did not respond to tools/call.")
