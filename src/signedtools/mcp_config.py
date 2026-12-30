"""Setup snippets for connecting AI apps to the SignedTools MCP server.

The server speaks MCP over Streamable HTTP, so nothing runs on your computer: the app connects
to the URL. /mcp lists the most used tools plus search_tools and run_tool, which reach every
tool; /free/<domain> lists one area's tools (for example /free/physics).
"""

from __future__ import annotations

import json

DEFAULT_URL = "https://signedtools.com"
APPS = ("claude-code", "claude-desktop", "cursor", "vscode", "generic")


def url(base_url: str = DEFAULT_URL, domain: str | None = None) -> str:
    return f"{base_url.rstrip('/')}/{'free/' + domain if domain else 'mcp'}"


def snippet(app: str, base_url: str = DEFAULT_URL, domain: str | None = None) -> str:
    """What to run or paste to connect an app, as text."""
    u = url(base_url, domain)
    if app == "claude-code":
        return f"Run in a terminal:\n\n  claude mcp add --transport http signedtools {u}\n"
    if app == "claude-desktop":
        return ("In Claude Desktop or claude.ai: Settings > Connectors > Add custom connector,\n"
                f"then paste this URL:\n\n  {u}\n")
    if app == "cursor":
        body = {"mcpServers": {"signedtools": {"url": u}}}
        return ("Add to ~/.cursor/mcp.json (all projects) or .cursor/mcp.json (one project):\n\n"
                + json.dumps(body, indent=2) + "\n")
    if app == "vscode":
        body = {"servers": {"signedtools": {"type": "http", "url": u}}}
        return "Add to .vscode/mcp.json in your project:\n\n" + json.dumps(body, indent=2) + "\n"
    if app == "generic":
        body = {"mcpServers": {"signedtools": {"type": "http", "url": u}}}
        return ("For any MCP client that takes a JSON config:\n\n"
                + json.dumps(body, indent=2) + "\n")
    raise ValueError(f"unknown app {app!r}; choose from {', '.join(APPS)}")
