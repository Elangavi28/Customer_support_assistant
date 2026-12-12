# MCP Server for Claude Desktop

This MCP server exposes the same customer support tools (`get_order_status`, `create_support_ticket`, `search_knowledge_base`) and knowledge base resources (`kb://files`, `kb://file/{name}`) over stdio.

## Running Manually

```bash
python -m mcp_server.server
```

## Claude Desktop Configuration

Add the following entry to your `claude_desktop_config.json` (adjust the `cwd` and Python path to match your local checkout):

```json
{
  "mcpServers": {
    "support-chatbot-memory": {
      "command": "python",
      "args": ["-m", "mcp_server.server"],
      "cwd": "/path/to/support-chatbot-memory",
      "env": {
        "DATABASE_URL": "sqlite:///./data/app.db",
        "REDIS_URL": "redis://localhost:6379/0"
      }
    }
  }
}
```
