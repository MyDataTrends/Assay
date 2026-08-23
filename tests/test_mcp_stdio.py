"""Regression tests for the MCP stdio transport.

These drive the server as a real MCP client does — a subprocess speaking
JSON-RPC over pipes — because every bug this file guards against was
invisible to in-process tests: they only appeared once stdin was a live pipe
held open by a client.
"""
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


class _StdioClient:
    """Minimal MCP client over stdio."""

    def __init__(self):
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "mcp_server"],
            cwd=str(REPO_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            env={**os.environ, "ASSAY_DISABLE_LLM": "1"},
        )
        self._q: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        # iter(readline) — file iteration would buffer short lines until EOF
        for line in iter(self.proc.stdout.readline, ""):
            line = line.strip()
            if line:
                self._q.put(line)

    def send(self, msg):
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def recv(self, want_id, timeout=60):
        end = time.time() + timeout
        while time.time() < end:
            try:
                line = self._q.get(timeout=1)
            except queue.Empty:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("id") == want_id:
                return msg
        raise AssertionError(f"no response for id={want_id} within {timeout}s")

    def call(self, call_id, name, arguments):
        self.send({"jsonrpc": "2.0", "id": call_id, "method": "tools/call",
                   "params": {"name": name, "arguments": arguments}})
        resp = self.recv(call_id)
        payload = json.loads(resp["result"]["content"][0]["text"])
        return payload, resp["result"].get("_meta", {})

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()


@pytest.fixture
def client():
    c = _StdioClient()
    try:
        yield c
    finally:
        c.close()


@pytest.mark.slow
def test_stdio_handshake_and_large_tools_list(client):
    """initialize + tools/list round-trip.

    tools/list is ~34KB; large responses previously broke the stream.
    """
    client.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2024-11-05", "capabilities": {},
        "clientInfo": {"name": "pytest", "version": "1"}}})
    info = client.recv(1)["result"]["serverInfo"]
    assert info["name"] == "assay-mcp"

    # A notification must be accepted silently and never answered
    client.send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    client.send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tools = client.recv(2)["result"]["tools"]
    assert len(tools) > 50
    # The payload must survive a single write intact (it is ~34KB)
    assert len(json.dumps(tools).encode()) > 30000


@pytest.mark.slow
def test_tool_call_completes_while_client_holds_stdin_open(client):
    """A tool call must finish immediately, not when the client disconnects.

    Regression: a background thread blocked reading stdin stalled the
    Windows Proactor loop, so awaited handlers only completed at EOF — a
    tool call took exactly as long as the client stayed connected.
    """
    client.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    client.recv(1)

    started = time.time()
    payload, _meta = client.call(2, "connect_file", {"path": "datasets/oil.csv"})
    elapsed = time.time() - started

    assert payload["success"] is True
    assert payload["data"]["rows"] == 1218
    # Generous bound: the bug made this scale with client lifetime
    assert elapsed < 30, f"tool call took {elapsed:.1f}s — stdin stall regression"

    # Session state persists across calls on the same connection
    conn_id = payload["data"]["connection_id"]
    described, _ = client.call(3, "describe_dataset", {"dataset_id": conn_id})
    assert described["data"]["shape"]["rows"] == 1218
