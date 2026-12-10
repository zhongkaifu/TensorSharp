# MCP servers

`TensorSharp.Server.Host --mcp-config mcp.json` connects to the [Model Context Protocol](https://modelcontextprotocol.io)
servers a JSON file lists and offers their tools to the model beside the host's own (`shell`, `apply_patch`, the skill
tools, `spawn_agent`, ...). The model calls one like any other tool, the host forwards the call to the server, and the
answer becomes the tool result. This is how OpenAI Codex reaches a browser, a desktop or a service: through an MCP server
rather than a tool of its own. TensorSharp now does the same.

## The configuration file

The file uses the `mcpServers` shape from Claude Desktop, Cursor and most MCP server READMEs, so a server's documented
snippet can be pasted in as it is:

```json
{
  "mcpServers": {
    "playwright": {
      "command": "npx",
      "args": ["@playwright/mcp@latest", "--headless", "--isolated"]
    },
    "files": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/srv/shared"],
      "disabledTools": ["move_file"]
    },
    "docs": {
      "url": "https://mcp.example.com/mcp",
      "headers": { "Authorization": "Bearer ${env:DOCS_MCP_TOKEN}" },
      "enabledTools": ["search_docs", "fetch_doc"],
      "toolTimeoutSec": 60
    }
  }
}
```

| Key | Meaning |
|---|---|
| `command`, `args`, `env`, `cwd` | A local server: the program to start, its arguments, variables set for it, and its working directory. It speaks JSON-RPC over stdin/stdout (MCP's stdio transport); its stderr goes to the host's debug log. |
| `envVars` | Names of the host's variables the server inherits. As in Codex, a local server inherits only what a program needs to run (`PATH`, `HOME`, `USER`, `LANG`, `TMPDIR`, ... on Windows `PATH`, `SYSTEMROOT`, `USERPROFILE`, `TEMP`, ...) and the certificate-bundle variables (`SSL_CERT_FILE`, `NODE_EXTRA_CA_CERTS`, ...); the host's other variables, its tokens and API keys among them, reach it only when named here or set in `env`. A .NET server started through its apphost may need `DOTNET_ROOT`. |
| `url`, `headers` | A remote server over MCP's Streamable HTTP transport, and headers sent with every request (an `Authorization` token, for example). The host keeps the session the server assigns and starts a new one if the server forgets it. |
| `type` | `stdio` or `http`. Optional: a `command` means stdio and a `url` means http. |
| `enabledTools` | When given, only these tools of the server are offered. |
| `disabledTools` | Tools that are never offered (applied after `enabledTools`). |
| `startupTimeoutSec` | Seconds the server has to start and list its tools. Default: 30. |
| `toolTimeoutSec` | Seconds one call may run before the host cancels it (it sends the server `notifications/cancelled`) and tells the model. Default: 300. |
| `disabled` | `true` keeps the entry in the file without connecting to it. |

`${env:NAME}` anywhere in a string value is replaced by that environment variable, so a token need not be written into
the file. A variable that is not set is a startup error, as is any other mistake in the file: an unknown `type`, both or
neither of `command` and `url`, or a value of the wrong kind. The error names the server and the key. A key this host does
not read (such as Cline's `autoApprove`) is reported as a warning. The flag can also be given as `TS_MCP_CONFIG`, or as
`"mcp-config"` in a `--config` file.

## What the model sees

Each tool is declared under Codex's name for it, `mcp__<server>__<tool>`, with the server's own description and input
schema. Characters outside `[A-Za-z0-9_-]` become `_`. A name longer than 64 characters, or one that two tools would share
once sanitized, ends in a short hash of the server and tool instead, so names are unique and stay the same across
restarts. The tools are listed in a fixed order, so the declarations, and the KV prefix of every conversation that
carries them, do not change from one request to the next.

The result the model reads is:

- the text items of the answer, in order;
- for an image or audio item, a note giving its type and size. When the request has a workspace (the Web UI, or
  `--code-exec`), the file is saved to `mcp/<server>-<tool>-<n>.<ext>` there and the note names that file, so `shell`
  or a skill can use it;
- for an embedded resource, its text (or a note for a binary one); for a resource link, its name and URI;
- the structured content as JSON when the answer has no text;
- for an answer with `isError`, a failed tool call carrying the server's message, which the model can read and act on.

A long result is cut to the model's window like any tool result: its head and its tail are kept.

## Which requests get the tools

Every request that offers host tools gets the MCP tools: the Web UI, and API requests on `/v1/chat/completions`,
`/v1/responses`, `/v1/messages` and `/api/chat` that carry no tools of their own. A client that runs its own tool loop
(it sends `tools`, or its history already holds tool calls) gets only its own tools, as it does for the host's other
tools. A structured-output request (`response_format`) gets no tools at all. A tool the request declares under the same
name as an MCP tool wins, with a warning in the log.

## Security

The servers are the operator's, as they are in Codex. A local server runs with the host's own user and permissions,
**outside** the code-execution sandbox, and a remote server is reached with whatever credentials its headers carry. Every
tool a server lists is offered unless `enabledTools` / `disabledTools` leave it out, and a call runs without asking anyone:
the server host has no per-call approval step. Only configure servers you would let the model use unattended, and use the
filters to leave out tools with side effects you do not want (deleting files, sending messages, buying things). A server
whose tool descriptions or results are written by someone else (a web page a browser server reads, an issue body a tracker
server returns) is a prompt-injection channel, just like a web page fetched by a skill.

## Browser and computer use

TensorSharp has no browser or desktop tool of its own; an MCP server provides one:

- **Browser.** [Playwright MCP](https://github.com/microsoft/playwright-mcp) (`npx @playwright/mcp@latest`) gives the
  model `browser_navigate`, `browser_snapshot` (the page's accessibility tree as text, which suits a text-only model),
  `browser_click`, `browser_type`, `browser_take_screenshot` and more. Add `--headless` on a server without a display,
  and `--isolated` to keep each run's profile in memory; `--allowed-origins` limits the sites it may open. The Playwright *skill* ([playwright_agent.md](playwright_agent.md))
  remains the way to drive a browser from scripts the model writes under `--code-exec`.
- **Desktop.** Any computer-use MCP server can be configured the same way. Its screenshots are saved to the workspace
  and named in the result. A text-only model cannot look at them: use a server that also returns a text or
  accessibility description of the screen.

## Tested servers

[eng/agent-harness/mcp-real/run.sh](../eng/agent-harness/mcp-real/run.sh) drives a real model through three
published servers at pinned versions: the reference "everything" server over stdio and over Streamable HTTP (tool results
with images, structured content and progress), the filesystem server (reads, writes, searches, and a read outside its directory that it refuses), and
Playwright MCP (navigating, clicking and filling a form on a page the script serves on 127.0.0.1). It checks each reply and
the server log's `mcp.tool-called` lines, and that a variable set for the TensorSharp server does not reach the MCP server.

## What is not supported

- The legacy HTTP+SSE transport (protocol revision 2024-11-05, a separate `/sse` endpoint). Servers that offer only that
  transport can be reached through a stdio bridge such as `mcp-remote`.
- OAuth sign-in for remote servers. Put a token in `headers` instead.
- Resources and prompts as their own features (`resources/list`, `prompts/get`), sampling, roots and elicitation. A
  server's request for any of these is answered "method not found".
- The interactive CLI (`TensorSharp.Cli`) and the TensorAgent apps. MCP is a server option.
