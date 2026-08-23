"""
Assay MCP Server - Model Context Protocol implementation.

This module provides an MCP server that exposes Assay's data analysis,
semantic merge, decisioning, and visualization capabilities as structured
tools for LLM-driven orchestration.

Supports both stdio and HTTP transports.
"""

from .config import MCPConfig
from .server import MCPServer, create_server
from .session import MCPSession, SessionManager

__all__ = [
    "MCPConfig",
    "MCPServer",
    "MCPSession",
    "SessionManager",
    "create_server",
]

__version__ = "0.1.0"
