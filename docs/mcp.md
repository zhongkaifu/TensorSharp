# MCP servers

TensorSharp connects to [Model Context Protocol](https://modelcontextprotocol.io) servers and offers their tools to the
model beside the host's own (`shell`, `apply_patch`, the skill tools, `spawn_agent`, ...). The model calls one like any
other tool, the host forwards the call to the server, and the answer becomes the tool result. This is how OpenAI Codex
reaches a browser, a desktop or a service: through an MCP server rather than a tool of its own. TensorSharp does the same,
in the server (`TensorSharp.Server.Host`, its Web UI and every chat API), the CLI (`TensorSharp.Cli`) and the TensorAgent
apps. One server is part of TensorSharp itself: `computer`, with which the model uses the programs on the machine
([Using the computer](computer_use.md)).

There are three ways to name servers: `--mcp <id>` picks them from a built-in catalog of free, popular servers (or
from your own), `--mcp-config <file>` reads any servers from a JSON file, and the Web UI, the CLI's `/mcp` and
TensorAgent's MCP sheet add, edit and delete servers of your own ([below](#your-own-servers)). They can be combined.

## The built-in catalog

`--mcp fetch,time` (or `TS_MCP=fetch,time`) starts catalog servers by id; `TensorSharp.Cli --list-mcp` prints the
catalog. Every entry is free to use and needs nothing to sign up for: a key, where one is listed, only raises a rate limit
or unlocks extra tools. All but `computer`, which has [checks of its own](computer_use.md#how-it-was-checked), are pinned to
the version that was checked end to end with a real model (below).

| Id | What it does | Runs as | Maintainer |
|---|---|---|---|
| `filesystem` | Read, write, edit, move and search files, only inside the workspace directory | `npx @modelcontextprotocol/server-filesystem@2.4.2` | Model Context Protocol |
| `git` | Status, diffs, log, branches and commits of the workspace's Git repository | `uvx mcp-server-git@2026.12.5` | Model Context Protocol |
| `fetch` | Download a web page and read it as Markdown | `uvx mcp-server-fetch@2026.12.5` | Model Context Protocol |
| `computer` | Use the programs on this computer: read their windows as text, click, type, press keys, scroll and take screenshots ([guide](computer_use.md)) | part of TensorSharp (macOS; Linux with X11) | TensorSharp |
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
| `chrome-devtools` | Web page analysis in a headless Chrome: performance traces and insights, Lighthouse audits, network requests, console, screenshots | `npx chrome-devtools-mcp@1.16.0 --headless --isolated` | Google (Chrome DevTools) |
| `markitdown` | A web page or a file (PDF, Word, Excel, PowerPoint, HTML, CSV, JSON, EPUB, ZIP) as Markdown, to read and analyze | `uvx markitdown-mcp@0.0.1a9` | Microsoft |
| `youtube-transcript` | The transcript (captions) of a YouTube video | `uvx mcp-youtube-transcript@0.3.5` | community (jkawamoto) |
| `excel` | Create, read and edit Excel workbooks: ranges, formulas, formatting, tables, charts, pivot tables, CSV | `uvx excel-mcp-server@2.5.2 stdio` | community (haris-musa) |
| `word` | Create and edit Word documents: headings, paragraphs, tables, pictures, styles, search and replace, PDF | `uvx --from office-word-mcp-server==1.1.11 word_mcp_server` | community (GongRzhe) |
| `powerpoint` | Build PowerPoint decks: slides, bullets, tables, charts, pictures, shapes, themes; read a deck's text | `uvx --from office-powerpoint-mcp-server==2.0.7 ppt_mcp_server` | community (GongRzhe) |
| `duckdb` | SQL over CSV, Parquet, JSON and Excel files in an in-memory DuckDB | `uvx mcp-server-motherduck@1.1.1 --db-path :memory: --read-write` | MotherDuck |
| `chart` | Charts from data (line, column, bar, pie, area, scatter, dual axes, histogram, radar, funnel) as images | `npx @antv/mcp-server-chart@0.9.10` | AntV (Ant Group) |
| `mermaid` | Mermaid diagrams (flowcharts, sequence, Gantt, mind maps) as PNG or SVG, rendered locally | `npx mcp-mermaid@0.4.1` | community (hustcc, AntV) |
| `yfinance` | Stock, ETF and index data: quotes, history, statements, analyst estimates, holders, news | `uvx yfmcp@0.14.1` | community (narumiruna) |
| `akshare` | China A-share data: quotes, history, statements, metrics, valuations, insider trades, news | `uvx akshare-one-mcp@0.5.3` | community (zwldarren) |
| `coingecko` | Cryptocurrency prices and market data (the model writes short SDK calls) | `https://mcp.api.coingecko.com/mcp` | CoinGecko |
| `image-generation` | Images from a text prompt, as a link or a saved file | `npx @pollinations/model-context-protocol@1.0.15` | Pollinations.ai |
| `image-editing` | Crop, resize, rotate, blur, recolor, fill, overlay, draw text and shapes; image metadata | `uvx imagesorcery-mcp@0.12.0` | community (sunriseapps) |
| `ffmpeg` | Video and audio editing: probe, trim, join, convert, compress, speed, audio extraction and loudness, subtitles, thumbnails | `npx @ash_j1997/ffmpeg-mcp-server@0.7.3` (needs FFmpeg) | community (Ashutos1997) |
| `calculator` | Exact arithmetic | `uvx mcp-server-calculator@0.3.0` | community (githejie) |
| `weather` | Current weather, forecasts and air quality for a city, from Open-Meteo | `uvx mcp_weather_server@0.6.1` | community (isdaniel) |
| `sequential-thinking` | A scratchpad for working through a hard problem step by step | `npx @modelcontextprotocol/server-sequential-thinking@2.2.1` | Model Context Protocol |

By task: **web analysis** `chrome-devtools`, `fetch`, `playwright`, `exa`, `markitdown`; **finance** `yfinance`,
`akshare`, `coingecko` (with `duckdb`, `excel` and `chart` for the analysis); **content analysis** `markitdown`,
`youtube-transcript`, `wikipedia`, `arxiv`; **reports** `excel`, `duckdb`, `chart`, `mermaid`, `word`; **slides**
`powerpoint`; **images** `image-generation`, `image-editing`; **video and audio** `ffmpeg`; **office** `word`,
`excel`, `powerpoint`, `markitdown`, `calculator`, `weather`, `time`; **desktop programs** `computer`.

- **Local servers** start through `npx` (Node.js, <https://nodejs.org>) or `uvx` (uv, <https://docs.astral.sh/uv/>),
  which download the pinned package on first use. The launcher is looked for on `PATH` and then where installers put
  it: `~/.local/bin` (uv's own installer), `~/.cargo/bin`, Homebrew (`/opt/homebrew/bin`, `/usr/local/bin`), MacPorts,
  Volta, asdf, mise, nvm's newest Node.js, and on Windows Scoop, winget, Chocolatey and the Node.js installer's folder.
  A host started from Finder, a service manager or a shell whose profile never adds `~/.local/bin` therefore still
  starts the uv servers; a server is started with those folders at the end of its `PATH`, so it also finds the `node`
  or `ffmpeg` it runs. A server whose launcher (or a program it needs, such as FFmpeg for `ffmpeg`) is in none of
  them is listed as unavailable, with what to install. `playwright` and `chrome-devtools` use the installed Google Chrome;
  on a Linux host that runs as root (a container, a cloud VM) they are started with Chrome's `--no-sandbox`, as
  Playwright's own container images do, because Chrome refuses to start as root with its sandbox on.
- **The git server** opens its workspace as a repository and exits when it is not one, so it is listed as unavailable,
  with the reason, when the workspace is not a Git repository. TensorAgent makes its own MCP workspace a repository.
- **Pinned dependencies.** The Python servers written for MCP's Python SDK 1.x (`word`, `powerpoint`,
  `youtube-transcript`, `weather`) are started with `--with "mcp<2"`: SDK 2.0 (July 2026) renamed what they import, and
  `uvx` would otherwise install it beside them and they would not start.
- **Fewer tools from large servers.** `chrome-devtools`, `excel`, `word`, `powerpoint`, `chart`, `image-generation`
  and `image-editing` list many more tools than a task needs (up to 14K tokens of declarations); their catalog entries
  offer a subset through `enabledTools`, so they fit a local model's window. Edit the server
  ([below](#your-own-servers)) to offer others.
- **The workspace.** `filesystem` and `git` see only the workspace: the working directory for the server and the CLI,
  and the app's own `workspace` folder for TensorAgent. `memory` keeps its graph, and `arxiv` its downloaded papers,
  under `~/.tensorsharp/mcp/<id>` (TensorAgent: its data folder's `mcp/<id>`).
- **Remote servers** are reached over Streamable HTTP. What the model sends them (search queries, repository names,
  the text of a question) leaves the machine; leave them off for private work. An optional key is read from the
  environment variable named in the table and sent as its header; an unset one is simply not sent.
- **Remote rendering.** `chart` draws on AntV's free service and `image-generation` on Pollinations.ai's, so the chart
  data and the prompt leave the machine; `mermaid` renders on this machine.
- **Not included:** servers that need an account to do anything (GitHub's, which needs a personal access token, Alpha
  Vantage, FRED, Jina's search), archived reference servers, servers that scrape search engines, and text-to-speech:
  the free ones checked either played the sound on the host's speakers or uploaded the audio to a third-party file
  host. Add any of these yourself ([below](#your-own-servers)). `word` and `powerpoint` are archived by their author
  but remain the most used Office servers (over 100,000 downloads a month each); they are pinned and checked like the
  rest.

### Turning servers on and off

- **Web UI.** The **MCP** button beside **Skills** lists the catalog, your own servers and the servers of `--mcp-config`
  with their state, tool count, any error, and what a server that is on still needs (macOS's permission for `computer`),
  with a filter box. It also turns servers on and off while the server runs (`POST /api/mcp/{id}` with
  `{"enabled": true}`), in a browser on the same machine as the server that was opened with [the link the server
  prints](#who-may-change-servers); what it turns on is saved and starts again with the server. Each chat can
  leave out servers that are on, and sends the ones it wants as `mcp_servers`.
- **An API request** on `/v1/chat/completions`, `/v1/responses`, `/v1/messages` or `/api/chat/ollama` opts in with
  `"mcp_servers": ["fetch", "time"]` and is offered the tools of only the servers it lists, and of no other server that is
  on; a listed name the host does not have adds nothing. Without the field (or with `[]`) it gets no MCP tools, as it
  gets none of the host's other tools unless it asks. The Web UI's chat sends the field to narrow the servers that are
  on (`[]` for none).
- **CLI.** `--mcp` and `--mcp-config` apply to a one-shot run and to `--chat`. In chat, `/mcp` lists the servers,
  `/mcp on <id>` starts one and `/mcp off <id>` stops it. The tool list in the system prompt changes, so the KV prefix
  is rebuilt, as `/skill` does.
- **TensorAgent.** The **MCP** sheet lists the catalog and your own servers with a switch per server. The servers turned
  on are saved and started again when the app starts. The phone app runs only remote servers; the Mac app runs local
  ones and `computer` too.

## Your own servers

Besides the catalog, each host keeps servers of the user's own, in the `mcpServers` format below:
`~/.tensorsharp/mcp-servers.json` for the server and the CLI, and `mcp-servers.json` in TensorAgent's data folder.

- **Add** a server: any local command or remote URL. It is checked as a `--mcp-config` entry would be, saved, and
  started at once, so the answer says whether it works and how many tools it gave. `${workspace}`, `${state}` and
  `${env:NAME}` work in its values as in the catalog; a variable need not be set to save the server, only to start it.
- **Edit** a server. Editing a catalog server saves your copy under the same id (its arguments, keys, tool filters);
  the list marks it *edited*, and **Reset** goes back to the catalog's settings. A running server restarts with the
  new settings; one that is off stays off.
- **Delete** a server: yours is forgotten; a catalog server is taken off the list (and any edit dropped) until it is
  **restored**.
- **Import** a whole `mcpServers` document (a Claude Desktop or Cursor configuration, a server's README snippet): each
  server is added, and the ones that cannot be are reported.
- A `--mcp-config` file's servers are listed and switched like the others but edited in that file.

Where:

- **Web UI.** The MCP dialog's **+ Add server**, **Import JSON**, and each row's **Edit**, **Reset** and **Delete**, with a
  form (a local program or a remote URL, its arguments, environment, headers and tool filters) or the server object as
  JSON. They appear only in a browser on the server's machine that was opened with the link the server prints. The
  endpoints, all but the first of which need the code of [that link](#who-may-change-servers):

  | Request | Does |
  |---|---|
  | `GET /api/mcp` | The list (each row's `source`: `catalog`, `custom` or `config`; `customized`; `editable`), the removed catalog servers, whether the request may change them (`canManage`) or lacks only the code (`needsCode`), and, where it may, the file's path |
  | `GET /api/mcp/servers/{id}` | A server's settings, for an editor |
  | `PUT /api/mcp/servers/{id}` | `{"server": {...}, "name": "...", "description": "..."}`: add or edit; answers with the row, any ignored keys (`warnings`) and why it did not start (`error`) |
  | `DELETE /api/mcp/servers/{id}` | Delete yours, or take a catalog server off the list |
  | `POST /api/mcp/servers/{id}/restore` | Put a catalog server back as the catalog has it |
  | `POST /api/mcp/servers` | `{"mcpServers": {...}}`: add every server of a document |

  The servers the Web UI turns on are saved too, and start again when the server does.
- **CLI.** `/mcp add <id> <command> [args...]`, `/mcp add <id> <url>` or `/mcp add <id> {json}`; `/mcp edit <id> {json}`;
  `/mcp show <id>` (the object to copy into an edit); `/mcp remove <id>`; `/mcp restore <id>`; `/mcp import <file>`.
  `--mcp <id>` and `--list-mcp` include your servers. The CLI starts only what `--mcp` names or `/mcp on` turns on.
- **TensorAgent.** The MCP sheet's add, import, edit, reset, delete and restore actions, the same as the Web UI's (the
  phone app adds remote servers only).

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
| `command`, `args`, `env`, `cwd` | A local server: the program to start, its arguments, variables set for it, and its working directory (default: the directory the host was started in; in TensorAgent, a folder of the server's own, `${state}`). It speaks JSON-RPC over stdin/stdout (MCP's stdio transport); its stderr goes to the host's debug log. |
| `envVars` | Names of the host's variables the server inherits. As in Codex, a local server inherits only what a program needs to run (`PATH`, `HOME`, `USER`, `LANG`, `TMPDIR`, ... on Windows `PATH`, `SYSTEMROOT`, `USERPROFILE`, `TEMP`, ...) and the certificate-bundle variables (`SSL_CERT_FILE`, `NODE_EXTRA_CA_CERTS`, ...); the host's other variables, its tokens and API keys among them, reach it only when named here or set in `env`. A .NET server started through its apphost may need `DOTNET_ROOT`. |
| `url`, `headers` | A remote server over MCP's Streamable HTTP transport, and headers sent with every request (an `Authorization` token, for example). The host keeps the session the server assigns and starts a new one if the server forgets it. |
| `builtin` | A server that is part of TensorSharp, by its name: `computer`. It starts no program, so `args`, `env` and `cwd` mean nothing to it. |
| `type` | `stdio`, `http` or `builtin`. Optional: a `command` means stdio, a `url` http and a `builtin` a server of TensorSharp's own. |
| `enabledTools` | When given, only these tools of the server are offered. |
| `disabledTools` | Tools that are never offered (applied after `enabledTools`). |
| `startupTimeoutSec` | Seconds the server has to start and list its tools. Default: 30. |
| `toolTimeoutSec` | Seconds one call may run before the host cancels it (it sends the server `notifications/cancelled`) and tells the model. Default: 300. |
| `disabled` | `true` keeps the entry in the file without connecting to it. |

`${env:NAME}` anywhere in a string value is replaced by that environment variable, so a token need not be written into
the file. A variable that is not set is a startup error, as is any other mistake in the file: an unknown `type`, none or
two of `command`, `url` and `builtin`, or a value of the wrong kind. The error names the server and the key. A key this
host does not read (such as Cline's `autoApprove`) is reported as a warning. The flag can also be given as
`TS_MCP_CONFIG`, or as `"mcp-config"` in a `--config` file.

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
  or a skill can use it. A model that sees also gets the picture itself ([below](#pictures));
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

### Pictures

A model that sees gets the first picture of a result in its prompt, in the place where the model's own chat template puts
the pictures of a tool: a `take_screenshot` of `computer`, a `browser_take_screenshot` of Playwright, a diagram. This needs a
vision encoder (the model's `--mmproj` file, or its vision download in TensorAgent) and a template with such a place. Any
other model gets the note alone.

- A picture of more than 1.3 million pixels (1280 x 1024) is made smaller first. It then takes about 1,300 tokens in most
  model families.
- The prompt shows one picture for every 5,000 tokens of the context window, and 16 at most. In a longer conversation the
  older ones become a note, several at a time, so that the KV cache serves the rounds in between. A window of less than
  5,000 tokens shows none.
- The copies made for the model lie in a folder of the host below your home folder, which neither other users nor the
  sandboxed commands of a chat can open. It holds up to 256 MB and is deleted when the host ends.

## Which requests get the tools

The Web UI's chat gets the tools of every server that is on (or of the ones its `mcp_servers` names). An API request
on `/v1/chat/completions`, `/v1/responses`, `/v1/messages` or `/api/chat/ollama`, with or without tools of its own, gets
the tools of only the servers it lists in `mcp_servers` (a name the host does not have adds nothing) and of no other: the host's tools, the servers restored from
`~/.tensorsharp/mcp-servers.json` included, reach an API request only when it asks for them (PC Watch's engine
comparison of 2026-12-14 found a plain completion reported at about 5,270 prompt tokens where other engines counted
about 1,900, the rest being the host's tool declarations and instructions). A structured-output request (`response_format`) gets no tools at all. A tool the request declares under the same
name as an MCP tool wins, with a warning in the log.

## Security

The servers are the operator's, as they are in Codex. A local server runs with the host's own user and permissions,
**outside** the code-execution sandbox, and a remote server is reached with whatever credentials its headers carry. Every
tool a server lists is offered unless `enabledTools` / `disabledTools` leave it out, and a call runs without asking anyone:
the server host has no per-call approval step. Only configure servers you would let the model use unattended, and use the
filters to leave out tools with side effects you do not want (deleting files, sending messages, buying things). A server
whose tool descriptions or results are written by someone else (a web page a browser server reads, an issue body a tracker
server returns) is a prompt-injection channel, just like a web page fetched by a skill.

### Who may change servers

Adding a server means running any program with your rights, so the server host takes a change only from you. At each start
it prints a link in its terminal:

```text
To change MCP servers in the Web UI, open this link in your own browser (it holds until the server stops; do not share it):
  http://127.0.0.1:5000/#mcp=<code>
```

Open it in the browser you use, on the same machine. The page remembers the code and can change servers until the server
stops; after a restart, open the new link. Everything else, chatting and seeing the list included, needs no code. A page
that lacks it says so in the MCP dialog.

The code is there for the agent's sake. The browser that an MCP server such as `playwright` drives, and a shell command
with network access, run on the same machine as yours. Without a code, a web page that misleads the model could have it
open the host's page and add a server there. They do not have the code: the host keeps it in memory, writes it to no file,
log or environment variable, and no endpoint returns it. Nor does the link's part after `#` go out with a request.

A program of your own sends the code as the header `X-TensorSharp-Mcp: <code>`, from the same machine; a browser also has to
be on the host's own page. With `--no-webui` the host prints that header instead of a link.

What this does not cover:

- A command that runs **outside** the sandbox (`--code-exec-unconfined` where there is no sandbox, as on Windows, or a
  local MCP server) has your rights already. It can edit `~/.tensorsharp/mcp-servers.json` or read your browser's storage.
- If you send the host's output to a file, the code is in that file. Keep it in your home folder, which the sandbox hides
  from the agent's commands, or anywhere else they cannot read.
- A browser MCP server that is attached to the browser you work in, rather than to one of its own, has what that browser has.

TensorAgent needs none of this: all of its page and its endpoints are closed to anything but the app's own window.

### Frames

The page of the server host and that of TensorAgent, which turn servers on, cannot be shown in a frame of another page.
There, a click meant for the other page could reach them.

`computer` reaches further than the others: whatever a click can do on the desktop, the model can do, with your rights.
[What it does not do](computer_use.md#what-it-does-not-do) and [what to know before you turn it
on](computer_use.md#before-you-turn-it-on) are in its guide.

## Browser and computer use

- **Browser.** [Playwright MCP](https://github.com/microsoft/playwright-mcp) (`npx @playwright/mcp@latest`) gives the
  model `browser_navigate`, `browser_snapshot` (the page's accessibility tree as text, which suits a text-only model),
  `browser_click`, `browser_type`, `browser_take_screenshot` and more. Add `--headless` on a server without a display,
  and `--isolated` to keep each run's profile in memory; `--allowed-origins` limits the sites it may open. The Playwright *skill* ([playwright_agent.md](playwright_agent.md))
  remains the way to drive a browser from scripts the model writes under `--code-exec`.
- **Desktop.** The catalog's `computer` server uses the programs of a Mac or of a Linux machine with X11, the browser you
  work in among them. It gives windows as text too, so the model need not see. It has a guide of its own:
  [Using the computer](computer_use.md). Any other computer-use MCP server can be configured as well.

## Tested servers

[eng/agent-harness/mcp-catalog/probe.sh](../eng/agent-harness/mcp-catalog/probe.sh) checks, without a model and in about
a minute, that every catalog server starts as the Web UI's switch starts it and answers one real call
([smoke.json](../eng/agent-harness/mcp-catalog/smoke.json): a file read, a fetched page, a workbook created, a CSV summed
in SQL, a chart drawn, a video trimmed, a stock's history, ...). It catches a server that a moved package or a newly
released dependency broke.

[eng/agent-harness/computer/computer_e2e.py](../eng/agent-harness/computer/computer_e2e.py) checks `computer` on a desktop of
its own, without a model ([what it covers](computer_use.md#how-it-was-checked)).

[eng/agent-harness/mcp-catalog/run.sh](../eng/agent-harness/mcp-catalog/run.sh) checks the catalog as users get it: it
starts every catalog server whose launcher is installed with `--mcp`, turns `time` on through `POST /api/mcp/time` (with the code from the server's output), and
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
- Local servers in the TensorAgent phone app, which cannot start programs, and `computer`, because a phone does not let an
  app use the others. Remote catalog servers work there.
