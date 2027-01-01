# Using the computer

[English](computer_use.md) | [中文](computer_use_zh-cn.md)

With the `computer` server the model can use the programs on the machine that TensorSharp runs on. It reads a window as
text, clicks, types, presses keys, scrolls, drags and takes screenshots. The server is an entry of the
[MCP catalog](mcp.md#the-built-in-catalog) and is switched on, chosen for a chat and configured like the others there, but
it is part of TensorSharp: nothing is downloaded and no other program is started. It is off until you turn it on.

| System | |
|---|---|
| macOS 14 or later: the server, the CLI and the TensorAgent Mac app | Supported, with a permission that only you can give ([below](#macos-the-permission)) |
| Linux with an X11 desktop: the server and the CLI | Supported ([what it needs](#linux-what-it-needs)). Wayland does not let a program use the others |
| Windows, iPhone, iPad, Android | Not available; the list of servers says why |

## Turning it on

- **Server and CLI.** Start with `--mcp computer`. In a CLI chat, `/mcp on computer` does the same. In the Web UI use the
  **MCP** button, in a browser on the server's own machine opened with [the link the server prints at
  start](mcp.md#who-may-change-servers).
- **TensorAgent on a Mac.** Open **☰ → MCP servers** and switch on **Computer**. Only this switch makes macOS ask for the
  permission.

Then say what you want done: "Open the calculator and work out 17.5 % of 2,340.", "What does the error on the screen
mean?", "Put these three addresses into the form in the browser, but do not send it."

Windows are read as text, so any model that can call tools can use the server. A model that sees also gets the
[screenshots](mcp.md#pictures).

### macOS: the permission

macOS lets a program use the others only after you have allowed it in **System Settings › Privacy & Security**. The
permission belongs to the app you started: TensorAgent, or the terminal that the server or the CLI runs in.

| macOS | Page for using programs | Page for screenshots |
|---|---|---|
| 14 | Accessibility | Screen Recording |
| 15, 26 | Accessibility | Screen & System Audio Recording |
| 27.0 to 27.2 | Device Control and Data Access | Screen & System Audio Recording |
| 27.3 or later | System & App Protection Override | Screen & System Audio Recording |

Without the permission the server is on, but each call answers with what to allow and where, and the list of servers says
the same. It works as soon as you have allowed it. For screenshots macOS may want the app started again. Everything but
screenshots works without the second permission.

Since macOS 27.3 you can allow single programs instead of all of them. This is the best way to limit what the model may
use. If macOS asks you about a program while the model is using it, the tool waits up to 30 seconds for your answer.

When a document is looked for by its name, macOS asks you once for each of the folders Desktop, Documents and Downloads
whether the program may look into it. The tool waits at least 15 seconds for each answer and then goes on with what it has found
elsewhere. The model is told that there is such a question, so that it can tell you.

### Linux: what it needs

- An X11 session with a window manager, which every desktop has. A server that is not started from the desktop itself (by
  a service manager, over SSH) needs the session's `DISPLAY`, `XAUTHORITY` and `DBUS_SESSION_BUS_ADDRESS`.
- The accessibility bus, from the package `at-spi2-core`, which most desktops install. Programs made with GTK, Qt and
  Chromium describe their windows through it. Without it the model can take screenshots and click, but types nothing.
- Browsers and other programs made with Chromium describe their windows only when they are started for it. `open_app` does
  that; one that runs already has to be closed and opened again. Until then nothing is typed into it either.

## The tools

They are named `mcp__computer__snapshot` and so on, and their declarations take about 1,000 tokens of the prompt. Names
and arguments follow those of [Playwright MCP](https://github.com/microsoft/playwright-mcp) where it has a tool for the same
thing: its `browser_click` is `click` here.

| Tool | Does |
|---|---|
| `list_apps` | Names the programs that have a window open or, with `installed`, those that can be opened |
| `open_app` | Opens a program or brings it to the front. `file`: a document to open in it, by its path, or by its name alone if it is in your home folder, on the desktop or in your documents or downloads. "notes" finds `notes.txt` there |
| `snapshot` | Reads a window as text. `ref`: one element of it, in more detail |
| `click` | Clicks an element (`ref`) or a point of the last screenshot (`x`, `y`, both from 0 to 1000). `button`, `doubleClick` |
| `type` | Types into a field (`ref`), or where the keyboard focus is. `submit`: presses Enter afterwards |
| `press_key` | Presses a key or a shortcut: `Enter`, `ArrowDown`, `ctrl+s`, on a Mac `cmd+s` |
| `scroll` | Scrolls a window, or the part of it that `ref` names |
| `drag` | Drags from one element or point to another |
| `take_screenshot` | Takes a picture of a window or of one element, for what is not text |
| `wait_for` | Waits until a text appears or goes, or for some seconds |

`app` names the program where no `ref` does. Without either, a tool uses the program that this chat used last. The last
screenshot is this chat's own as well.

A window reads like this (GNOME's calculator, shortened):

```text
Window "Calculator" of Calculator:
- button "Undo" [ref=e1]
- button "Basic" [ref=e2]
- list [ref=e7]
  - option "7×8 = 56" [ref=e8]
  - option "12+30 = 42" [ref=e9]
- textbox [ref=e10]: 42
- button "C" [ref=e11]
- button "7" [ref=e16]
- button "=" [ref=e30]
```

- An action answers with the window as it is once it has settled, so the model needs no extra look.
- The window of a small program takes 500 to 1,500 characters, and no window more than about 6,000. What was left out is
  named, with the `ref` that shows it.
- Text goes in as it is, in any script, and the clipboard is not touched. The line breaks within it do not send it: in the
  field of a chat they are typed as Shift+Enter. In a notebook such as Jupyter's, that key runs the cell.
- In a spreadsheet the tabs and line breaks of a text go on to other cells, so that a whole table can go in at once.
- If an input method for Chinese, Japanese or Korean is on, switch it to Latin letters while the model works. In browsers
  and other programs made with web technology it may take the typed letters for its own.
- Some windows do not describe what is in them, such as those of games and remote desktops. The model can take a screenshot
  and click a point of it. It can type there only after such a click ([what that means](#where-these-limits-end)).

## What it does not do

These limits are in the code. The model cannot talk its way around them.

- **Its own host.** It does not touch TensorAgent's windows, nor a browser window that shows a page of the server, whatever
  its title is. The questions the app asks you are for you alone. `open_app` does not open the files with their settings:
  `~/.tensorsharp`, the file given with `--mcp-config`, TensorAgent's own data.
- **Passwords and permissions.** It stays away from the system's password and permission dialogs, sign-in and payment
  sheets, password managers, and the page on which a browser shows the passwords it keeps. Where such a window covers
  another one, no screenshot of that one is taken. The model types and pastes nothing into password fields, and no key is
  pressed there but Enter, Tab and Escape. It does not get to see what they hold, also when you let the window show it.
  While the screen is locked it does nothing. macOS's System Settings can be looked at, not changed.
- **Terminals.** It types and pastes nothing into terminals, a terminal inside an editor, or launchers such as Spotlight
  and script editors, which run what is typed. That would go around the sandbox of the model's own `shell` tool. They can
  be looked at.
- **Unknown fields.** When a window describes its fields, but not which of them has the keyboard focus, nothing is typed.
  The model is told to click the field first.
- **Files that start programs.** `open_app` opens documents. It refuses launchers, installers, programs and scripts that
  may be run, also behind a link. A file manager gets nothing but folders to open.
- **One action at a time** on a machine, whatever number of chats and hosts there are. **Stop** ends an action at once and
  releases every key and button it holds. So does switching the server off.
- **Logs.** The tools log which of them was used in which program, not what was typed or read. What the server logs of the
  chat itself does not change.

The tools' descriptions also tell the model to ask you before anything that sends, buys, deletes or cannot be undone. That
is an instruction, and a model can fail to follow it.

### Where these limits end

- A program does for the model what it does for you. The Open dialog of an editor and a double click in a file manager
  reach all your files, among them programs and TensorSharp's own settings.
- Password managers and terminals are known by their names, and a terminal inside another program by what that program
  says of it. One that is not known is used like any other program.
- A page of the server is known by its address on this machine and by its title. Where a proxy gives it another address,
  only the title tells.
- In a window, or a part of one, that does not describe what is in it, nothing tells the tools whether the model types into a
  password field or a terminal, for example that of another machine in a remote desktop. A screenshot of it shows all that
  you see there.
- A password that a window shows already when the model looks at it for the first time is a text like any other.
- The model can paste what you have copied and read it there, also a password that you copied from a password manager.
- GNOME asks for passwords and permissions without a window of its own, so a screenshot of a window behind it can show the
  question.
- A browser that fills in the passwords it keeps does so here too. The model does not see them, but it can send the form.
- While a long text is typed key by key, the tools watch the window, but not whether the program moves the focus within it.

## Before you turn it on

- The model acts with your rights and outside the sandbox. In a mail program it can send a mail, in a file manager it can
  delete a file or start a script with a double click.
- Everyone who can use the server's chat can use the desktop of the server's machine. Only your
  browser on that machine can turn servers on, but a server that is on serves every chat, and every API request that names it in `mcp_servers`. Do not
  turn it on where others can reach the server.
- What a window shows was often written by someone else: a web page, a mail, a document. Such a text can try to give the
  model orders ([Security](mcp.md#security)). Stay near while it works, or give it a user account or a virtual
  machine of its own.
- You and the model share one pointer and one keyboard. Let go of them while it works.

## How it was checked

[eng/agent-harness/computer/computer_e2e.py](../eng/agent-harness/computer/computer_e2e.py) starts an X11 desktop of its own
and uses GTK 3, GTK 4, Qt 5 and Chromium programs through the same path as a chat, without a model: clicks, typing in
several scripts, shortcuts, menus, long lists and texts, drags, screenshots, the refusals above, cancelling, and two hosts
at once. It compares what the tools report with what the programs did, such as the files they saved. All 31 checks pass on
Ubuntu 24.04 with the window managers of Openbox, GNOME (mutter) and Xfce.
[agent_e2e.py](../eng/agent-harness/computer/agent_e2e.py) beside it gives a model of your choice a few tasks on such a
desktop, and judges them by what the programs did and by the reply.

On macOS, [mac_e2e.py](../eng/agent-harness/computer/mac_e2e.py) checks the same path on the desktop you are logged in to,
with a window of its own and Apple's Calculator, TextEdit and System Settings: forms, passwords, long texts in several
scripts, shortcuts, menus, a table, a document that is found by its name, cancelling. Start it when you do not need the Mac
for a minute: it takes the pointer and the keyboard, and stops when you touch them. A program that you have open is left
alone, and its check skipped. On macOS 27.3 nine of the eleven checks have passed. The other two have not run there yet:
screenshots with clicks at their points, because the terminal was not allowed to take pictures, and the document in
TextEdit, which was in use.
