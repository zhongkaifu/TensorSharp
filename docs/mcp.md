# MCP servers

TensorSharp connects to [Model Context Protocol](https://modelcontextprotocol.io) servers and offers their tools to the
model beside the host's own (`shell`, `apply_patch`, the skill tools, `spawn_agent`, ...). The model calls one like any
other tool, the host forwards the call to the server, and the answer becomes the tool result. This is how OpenAI Codex
reaches a browser, a desktop or a service: through an MCP server rather than a tool of its own. TensorSharp does the same,
in the server (`TensorSharp.Server.Host`, its Web UI and every chat API), the CLI (`TensorSharp.Cli`) and the TensorAgent
apps.

There are two ways to name servers: `--mcp <id>` picks them from a built-in catalog of free, popular servers, and
`--mcp-config <file>` reads any servers from a JSON file. Both can be given together.

## The built-in catalog

`--mcp fetch,time` (or `TS_MCP=fetch,time`) starts catalog servers by id; `TensorSharp.Cli --list-mcp` prints the
catalog. Every entry is free to use, pinned to the version that was checked end to end with a real model (below), and
needs nothing to sign up for: a key, where one is listed, only raises a rate limit or unlocks extra tools.

| Id | What it does | Runs as | Maintainer |
|---|---|---|---|
| `filesystem` | Read, write, edit, move and search files, only inside the workspace directory | `npx @modelcontextprotocol/server-filesystem@2.4.2` | Model Context Protocol |
| `git` | Status, diffs, log, branches and commits of the workspace's Git repository | `uvx mcp-server-git@2026.12.5` | Model Context Protocol |
| `fetch` | Download a web page and read it as Markdown | `uvx mcp-server-fetch@2026.12.5` | Model Context Protocol |
| `playwright` | Drive a headless Google Chrome: open pages, read them as text, click, type, fill forms | `npx @playwright/mcp@0.0.86 --headless --isolated` | Microsoft |
| `memory` | A knowledge graph of facts the model stores and looks up across chats | `npx @modelcontextprotocol/server-memory@2.2.3` | Model Context Protocol |
| `time` | The current time in any time zone, and conversions | `uvx mcp-server-time@2026.12.5` | Model Context Protocol |
| `wikipedia` | Search Wikipedia and read articles | `uvx wikipedia-mcp@2.0.1` | community (Rudra-ravi) |
| `arxiv` | Search arXiv papers and read abstracts and full papers | `uvx arxiv-mcp-server@0.8.2` | community (blazickjp) |
| `exa` | Web search, and reading the pages found | `https://mcp.exa.ai/mcp` (optional `EXA_API_KEY`) | Exa Labs |
| `context7` | Current, version-specific library documentation and examples | `https://mcp.context7.com/mcp` (optional `CONTEXT7_API_KEY`) | Upstash |
| `microsoft-learn` | Microsoft's official docs and samples: .NET, C#, Azure, Windows | `https://learn.microsoft.com/api/mcp` | Microsoft |
| `deepwiki` | Questions about any public GitHub repository | `https://mcp.deepwiki.com/mcp` | Cognition |
| `huggingface` | Models, datasets and Spaces on the Hugging Face Hub | `https://huggingface.co/mcp` (optional `HF_MCP_TOKEN`) | Hugging Face |
| `grep-app` | Search the code of public GitHub repositories for a string or pattern | `https://mcp.grep.app` | Vercel |

- **Local servers** start through `npx` (Node.js, <https://nodejs.org>) or `uvx` (uv, <https://docs.astral.sh/uv/>),
  which download the pinned package on first use. A server whose launcher is not on `PATH` is listed as unavailable,
  with what to install. `playwright` uses the installed Google Chrome.
- **The workspace.** `filesystem` and `git` see only the workspace: the working directory for the server and the CLI,
  and the app's own `workspace` folder for TensorAgent. `memory` keeps its graph, and `arxiv` its downloaded papers,
  under `~/.tensorsharp/mcp/<id>` (TensorAgent: its data folder's `mcp/<id>`).
- **Remote servers** are reached over Streamable HTTP. What the model sends them (search queries, repository names,
  the text of a question) leaves the machine; leave them off for private work. An optional key is read from the
  environment variable named in the table and sent as its header; an unset one is simply not sent.
- **Not included:** servers that need an account to do anything (GitHub's, which needs a personal access token, can be
  added with `--mcp-config`), archived reference servers, and servers that scrape search engines.

### Turning servers on and off

- **Web UI.** The **MCP** button beside **Skills** lists the catalog and the servers of `--mcp-config` with their
  state, tool count and any error. In a browser on the same machine as the server it also turns servers on and off
  while the server runs (`POST /api/mcp/{id}` with `{"enabled": true}`; refused from other machines and other origins,
  like Studio's controls). Each chat can leave out servers that are on, and sends the ones it wants as `mcp_servers`.
- **Any API request** can narrow the servers it is offered with `"mcp_servers": ["fetch", "time"]` (`[]` for none) on
  `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/api/chat` and the Web UI's chat.
- **CLI.** `--mcp` and `--mcp-config` apply to a one-shot run and to `--chat`. In chat, `/mcp` lists the servers,
  `/mcp on <id>` starts one and `/mcp off <id>` stops it. The tool list in the system prompt changes, so the KV prefix
  is rebuilt, as `/skill` does.
- **TensorAgent.** The **MCP** sheet lists the catalog with a switch per server. The servers turned on are saved and
  started again when the app starts. The phone app runs only remote servers; the Mac app runs local ones too.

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

Every result is held to the request's read limit (a quarter of the context window, from 8 KB to 48 KB), keeping its
head and its tail and naming how much was cut, as Codex caps each tool output; a long Wikipedia article no longer fills a
32K window by itself. It is then fitted to the remaining window like any tool result.

A parameter whose schema says more than a type (an array's `items`, an object's `properties`) is declared to the model
with its whole schema, so the model sees the fields an argument takes. A call the model finished writing but that cannot
be read (an argument's value running past its closing tag, JSON that does not parse) is not run and not dropped: the host
answers it with what was wrong, and the model writes it again.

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

[eng/agent-harness/mcp-catalog/run.sh](../eng/agent-harness/mcp-catalog/run.sh) checks the catalog as users get it: it
starts every catalog server whose launcher is installed with `--mcp`, turns `time` on through `POST /api/mcp/time`, and
sends a real model the 18 tasks of [cases.json](../eng/agent-harness/mcp-catalog/cases.json): a file read and write, a
commit and the working tree's status, a fetched page, a click on a local page, a fact stored and recalled in another
chat, two time questions, and one lookup on each knowledge and documentation server. Each task names its server
(`mcp_servers`), and passes only when the reply holds the expected answer, the server log shows that server's tool was
called (and, for a write the next task reads, that it succeeded), and no other server was called.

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
- Local servers in the TensorAgent phone app, which cannot start programs. Remote catalog servers work there.
