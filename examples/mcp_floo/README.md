# MCP Floo Example

Demonstrate how an agent can call tools from Floo's remote MCP server.
Floo lets your agent build and run production web apps: hosting, Postgres,
auth, scheduled jobs and storage, managed through MCP.

This example uses the `streamable-http` transport, since Floo's MCP server
is a remote Streamable HTTP endpoint that authenticates with your Floo API
key as a Bearer token. See the
[Floo MCP docs](https://getfloo.com/docs/guides/mcp) for how to get a key.

Make sure temporal is running:
```shell
temporal server start-dev
```

Ensure you have `OPENAI_API_KEY` and `FLOO_KEY` in the .env file:
```
OPENAI_API_KEY=<YOUR_OPENAI_API_KEY>
FLOO_KEY=<YOUR_FLOO_API_KEY>
```

Run the script:
```shell
python main.py
```
