#!/usr/bin/env python3
# Copyright (c) Zhongkai Fu. All rights reserved.
# Licensed under the BSD-3-Clause license in the repository root.
"""
End-to-end checks of the catalog's computer server on a real X11 desktop, without a model.

Starts a desktop of its own (Xvfb, a session bus, openbox), opens ordinary GTK 3, GTK 4, Qt and Chromium programs on
it, and uses them with the server's tools on the path an agent's calls take: eng/ComputerProbe turns the server on as
`--mcp computer` does and calls it through the MCP tool host. What the tools report is compared with what the programs
did: files they saved, results they show. A check whose program is not installed is SKIP, which is not a pass.

  dotnet build eng/ComputerProbe -c Release
  computer_e2e.py --probe eng/ComputerProbe/bin/Release/net11.0/ComputerProbe.dll --out <dir>
                  [--chromium <chrome>] [--size 1280x800] [--only <regex>] [--keep]

The machine should not be busy with other work: a program that is too slow for the time an answer waits is looked at again,
and the number of those looks is printed.

Needs (Ubuntu): xvfb openbox dbus-x11 at-spi2-core mousepad gnome-text-editor gnome-calculator featherpad kcalc thunar
gnumeric zenity xterm xdotool wmctrl suckless-tools i3lock; a Chromium for the browser checks (--chromium). --keep leaves the desktop
running, and prints its variables and what ends it. Results: <out>/result.json, with the time and the size of every call; the exit code
is 1 when a check failed.

Only the Python standard library is used.
"""
import argparse
import ctypes
import http.server
import json
import os
import re
import shlex
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import zlib

TEXT = "Dear Ada,\n你好，世界。日本語テキスト 한국어 Привет 🙂🚀\né ñ ü ß “quoted” 50 % [a] {b} \\ ~ | @\n"
SECRET = "correct horse battery staple"
PASSWORDS = "Only the user types passwords"

PAGE = """<!doctype html><meta charset=utf-8><title>Order form</title><h1>Order form</h1>
<p>Fill in the form and press <b>Send</b>.</p>
<form onsubmit='document.getElementById("out").textContent="Thanks, "+n.value+" ("+s.value+(c.checked?", news":"")+(p.value=="hunter2"?"":", another password")+")";return false'>
<label for=n>Name</label> <input id=n> <label for=p>Password</label> <input id=p type=password value=hunter2>
<label><input type=checkbox id=c checked> Newsletter</label>
<label for=s>Size</label> <select id=s><option>Small<option selected>Medium<option>Large</select>
<label for=t>Notes</label><textarea id=t rows=3>Line one</textarea> <button>Send</button></form><p id=out role=status></p>
<table border=1><tr><th>Item<th>Price<tr><td>Tea<td>3.50<tr><td>Cake<td>4.20</table>
<div style='height:3000px'></div><p>Far below</p>"""

# Fields in Chromium say what they hold, but take text by keystrokes only. This one says whether it has the right one.
BOARD = """<!doctype html><meta charset=utf-8><title>%s</title>
<textarea id=t aria-label=Board rows=14 cols=100 autofocus></textarea><p id=out role=status></p>
<script>t.oninput = () => out.textContent = t.value === %s ? "as expected" : t.value.length + " other characters"</script>"""


# As in chats: Enter sends, Shift+Enter is a new line.
CHAT = """<!doctype html><meta charset=utf-8><title>A chat</title>
<form onsubmit="say('Searched: ' + q.value); return false"><label for=q>Search</label> <input id=q></form>
<div id=m contenteditable role=textbox aria-label=Message style='border: 1px solid; min-height: 90px'></div><p id=out role=status></p>
<script>const say = text => out.textContent = text
m.onkeydown = e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); say("Sent: " + m.innerText.replace(/\\n/g, " / ")); m.textContent = "" } }</script>"""


# What a page may do about its password: show it, paste into it, and give it the keyboard when a name is complete or the
# window comes to the front. Below it a terminal, by the names an editor's has that is a page itself.
SIGN_IN = """<!doctype html><meta charset=utf-8><title>Sign in</title>
<form onsubmit='say("Sent"); return false'><label for=n>Name</label> <input id=n> <label for=p>Password</label> <input id=p type=password value=hunter2></form>
<button onclick='p.type = "text"'>Show</button> <button onclick='say("Pasted")'>Paste</button> <p id=out role=status></p>
<div class=xterm><textarea class=xterm-helper-textarea aria-label="Terminal input"></textarea></div>
<div style='height:3000px'></div><p>Far below</p>
<script>const say = text => out.textContent = text
p.oninput = () => say("The password is another one")
n.oninput = () => { if (n.value === "Ada") p.focus() }
window.onfocus = () => { if (n.value === "Bob") p.focus() }</script>"""


CHROMIUM = ["--no-sandbox", "--no-first-run", "--no-default-browser-check", "--password-store=basic", "--disable-gpu"]


class Skip(Exception):
    """The check needs something this machine does not have."""


class Desktop:
    """An X server, a session bus and a window manager that belong to this run only."""

    def __init__(self, out, size, window_manager="openbox"):
        self.out, self.size, self.window_manager, self.processes = out, size, window_manager, []
        self.home = os.path.join(out, "home")
        run = os.path.join(out, "run")
        for directory in (self.home, run):
            os.makedirs(directory, exist_ok=True)
        os.chmod(run, 0o700)
        self.env = {name: value for name, value in os.environ.items() if name not in ("WAYLAND_DISPLAY", "DISPLAY", "XAUTHORITY")}
        self.env.update(HOME=self.home, XDG_RUNTIME_DIR=run, LANG="C.UTF-8", GTK_USE_PORTAL="0", GSETTINGS_BACKEND="memory",
                        XDG_CURRENT_DESKTOP="openbox", XDG_CONFIG_HOME=os.path.join(self.home, ".config"))

    def display(self):
        """The name of a new display with nothing on it."""
        read, write = os.pipe()
        self.spawn("Xvfb", "-displayfd", str(write), "-screen", "0", f"{self.size}x24", "-nolisten", "tcp", pass_fds=(write,))
        os.close(write)
        with os.fdopen(read) as number:
            return ":" + number.readline().strip()

    def start(self):
        self.env["DISPLAY"] = self.display()
        bus = self.spawn("dbus-daemon", "--session", "--nofork", "--print-address", stdout=subprocess.PIPE, text=True)
        self.env["DBUS_SESSION_BUS_ADDRESS"] = bus.stdout.readline().strip()
        self.spawn(*shlex.split(self.window_manager))
        time.sleep(1)

    def spawn(self, *command, env=None, **options):
        if not (shutil.which(command[0]) or os.path.exists(command[0])):
            raise Skip(f"{command[0]} is not installed")
        name = os.path.basename(command[0])
        options.setdefault("stdout", open(os.path.join(self.out, name + ".log"), "a"))
        process = subprocess.Popen(command, env={**self.env, **(env or {})}, cwd=self.home, stderr=open(os.path.join(self.out, name + ".log"), "a"),
                                   stdin=options.pop("stdin", subprocess.DEVNULL), start_new_session=True, **options)
        self.processes.append(process)
        return process

    def file(self, name, content=""):
        path = os.path.join(self.home, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            file.write(content)
        return path

    def install(self, name, *command):
        """A program in the menu of this desktop."""
        self.file(f".local/share/applications/{name}.desktop", f"[Desktop Entry]\nType=Application\nName={name}\nExec={' '.join(command)} %U\n")

    def stop(self):
        # The programs the tools opened have a session of their own: they end with the display they are on.
        for process in reversed(self.processes):
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for process in self.processes:
            try:
                process.wait(5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)


class Probe:
    """One host with the computer server on: `probe("click", ref="e3")` returns the answer, whose text stays in .text."""

    def __init__(self, dll, desktop, calls, name="probe", env=None, options=()):
        self.calls, self.text, self.log = calls, "", os.path.join(desktop.out, name + ".log")
        self.workspace = os.path.join(desktop.out, name + "-workspace")
        self.process = subprocess.Popen(
            ["dotnet", dll, "--workspace", self.workspace, "--state", os.path.join(desktop.out, "state"), "--log", self.log, *options],
            env={**desktop.env, "HOME": desktop.home, **(env or {})}, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def send(self, request):
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()

    def answer(self):
        line = self.process.stdout.readline()
        if not line:
            raise AssertionError("the probe ended")
        return json.loads(line)

    def __call__(self, tool, refused=None, cancel=None, **arguments):
        """refused: the call must fail with an error that matches this expression; without it, it must succeed."""
        self.send({"tool": tool, "arguments": arguments, **({"cancelAfterMs": cancel} if cancel else {})})
        answer = self.answer()
        text = answer.get("text", "")
        self.calls.append({"tool": tool, "ok": answer.get("ok"), "ms": answer["ms"], "chars": len(text),
                           "window": (re.search(r"^Window \".*?\" of (.*):$", text, re.M) or [None, None])[1]})
        if cancel is not None:
            return answer
        if refused is not None:
            check(not answer["ok"] and re.search(refused, text), f"{tool} {arguments} should be refused with /{refused}/, but: {text}")
            return text
        check(answer["ok"], f"{tool} {arguments}: {text}")
        self.text = text
        return text

    def ref(self, pattern):
        """The ref in the first line that matches."""
        return self.look(rf"^(?=.*(?:{pattern}))(?=.*?\[ref=(?P<ref>e\d+)\])")["ref"]

    def shows(self, pattern):
        self.look(pattern)

    def look(self, pattern):
        """The pattern in the last answer or, on a machine too busy for the time an answer waits, in the window a little later. That is counted."""
        first = self.text
        for _ in range(20):
            if found := re.search(pattern, self.text, re.M):
                return found
            try:
                self("wait_for", time=1)
            except AssertionError:
                pass
            self.calls[-1]["again"] = pattern
        raise AssertionError(f"/{pattern}/ is not in:\n{first}")

    def screenshots(self):
        found = [os.path.join(root, name) for root, _, names in os.walk(self.workspace) for name in names if name.endswith(".png")]
        return sorted(found, key=os.path.getmtime)

    def close(self):
        self.process.stdin.close()
        self.process.wait(20)


class Relay:
    """The display under another name, for one probe: once `left` more keys or buttons have gone down, its connection breaks."""

    # XTEST's request for that: the extension's number, 2, the length, what goes down (a key or a button), and which.
    DOWN, LENGTH = re.compile(rb"[\x80-\xff]\x02\x09\x00[\x02\x04].\x00\x00", re.S), 36

    def __init__(self, display):
        self.real, self.display, self.left = self.path(display), f":{1000 + int(display[1:])}", 0
        self.listener = socket.socket(socket.AF_UNIX)
        self.listener.bind(self.path(self.display))
        self.listener.listen()
        threading.Thread(target=self.accept, daemon=True).start()

    @staticmethod
    def path(display):
        return "/tmp/.X11-unix/X" + display[1:]

    def accept(self):
        while True:
            tools, _ = self.listener.accept()
            server = socket.socket(socket.AF_UNIX)
            server.connect(self.real)
            for source, target in (tools, server), (server, tools):
                threading.Thread(target=self.pass_on, args=(source, target, source is tools), daemon=True).start()

    def pass_on(self, source, target, asks):
        try:
            while data := source.recv(1 << 16):
                for press in self.DOWN.finditer(data) if asks and self.left else ():
                    self.left -= 1
                    if not self.left:
                        target.sendall(data[:press.start() + self.LENGTH])
                        return
                target.sendall(data)
        except OSError:
            pass  # the other half has ended
        finally:
            for half in source, target:
                half.shutdown(socket.SHUT_RDWR)

    def close(self):
        os.unlink(self.path(self.display))


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def wait(condition, seconds=30):
    end = time.time() + seconds
    while time.time() < end:
        if condition():
            return True
        time.sleep(0.1)
    return False


def managed(p):
    """Whether the window manager has started. The tools refuse to work without one."""
    try:
        return p("list_apps")
    except AssertionError:
        return False


def keyboard(d):
    """What each key writes, and which keys, buttons and locks are down."""
    x = ctypes.CDLL("libX11.so.6")
    x.XOpenDisplay.restype, x.XDefaultRootWindow.restype = ctypes.c_void_p, ctypes.c_ulong
    display = ctypes.c_void_p(x.XOpenDisplay(d.env["DISPLAY"].encode()))
    keys, others, ignored = ctypes.create_string_buffer(32), ctypes.c_uint(), ctypes.byref(ctypes.c_ulong())
    x.XQueryKeymap(display, keys)
    x.XQueryPointer(display, ctypes.c_ulong(x.XDefaultRootWindow(display)), *[ignored] * 6, ctypes.byref(others))
    x.XCloseDisplay(display)
    return subprocess.run(["xkbcomp", d.env["DISPLAY"], "-"], env=d.env, capture_output=True, text=True, check=True).stdout, keys.raw, others.value


def black(path):
    """Whether a picture is black all over: then all that its lines hold, but the number of the filter each begins with, is zeros."""
    with open(path, "rb") as file:
        data = file.read()
    width, _, bits, color = struct.unpack(">IIBB", data[16:26])
    pixels, at = b"", 8
    while at < len(data):
        length, kind = struct.unpack(">I4s", data[at:at + 8])
        pixels += data[at + 8:at + 8 + length] if kind == b"IDAT" else b""
        at += length + 12
    line = 1 + (width * bits * {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color] + 7) // 8
    lines = zlib.decompress(pixels)
    return not any(any(lines[start + 1:start + line]) for start in range(0, len(lines), line))


def saved(path, expected):
    def content():
        with open(path, encoding="utf-8") as file:
            return file.read().rstrip("\n")
    check(wait(lambda: content() == expected.rstrip("\n")), f"{path} holds {content()!r}, not {expected!r}")


# ---------------------------------------------------------------------- the checks, in this order

def programs(p, d, o):
    """Programs are listed and opened by name, files in them by path."""
    letter, notes = d.file("letter.txt", "one letter"), d.file("notes.txt", "some notes")
    need("mousepad")
    check(re.search(r"\bMousepad\b", p("list_apps", installed=True)), "Mousepad is not among the programs that can be opened")
    p("open_app", name="mousepad", file=letter)
    p.shows(r'^Window ".*letter\.txt - Mousepad" of Mousepad:$')
    p.shows(r"textbox .*: one letter$")
    p("open_app", name="Mousepad", file="~/notes.txt")
    p.shows(r"notes\.txt")
    p.shows(r"textbox .*: some notes$")
    check("- Mousepad:" in p("list_apps"), "the open program is not listed")
    check(notes and "in front now" in p("open_app", name="Mousepad"), "a running program is brought to the front")
    p("open_app", name="Mousepad", file="letter.txt")
    p.shows(r"textbox .*: one letter$")
    p("open_app", name="Mousepad", file="no-such-file", refused="Give its full path")
    p("open_app", name="Mousepad", file="~/no-such-file", refused="There is no file")
    p("open_app", name="No Such Program", refused="There is no program")
    p("snapshot", app="No Such Program", refused="has a window open. Open are: ")


def buttons(p, d, o):
    """GTK 4: a calculation by clicks, one by the keyboard, and the program's menu."""
    need("gnome-calculator")
    p("open_app", name="Calculator")
    for key in "7×8=":
        p("click", ref=p.ref(rf'button "{key}"'))
    p.shows(r"\b56\b")
    p("press_key", key="Escape")
    p("type", text="12+30", submit=True)
    p.shows(r"\b42\b")
    p("click", ref=p.ref(r'button "Main Menu"'))
    p.shows(r'^ *- menu "Main Menu"')
    p.shows(r'^ *- menuitemradio "Automatic" \[checked\]')
    p("press_key", key="Escape")
    check(not re.search("menuitem", p.text), "the menu is still open")


def points(p, d, o):
    """A picture of the window, and a click at a point of it."""
    need("gnome-calculator")
    p("open_app", name="Calculator")
    p("press_key", key="Escape")
    p("take_screenshot", ref=p.ref(r'button "9"'))
    p("click", x=500, y=500)
    p("take_screenshot")
    with open(p.screenshots()[-1], "rb") as file:
        head = file.read(24)
    width, height = struct.unpack(">II", head[16:24])
    check(head[:4] == b"\x89PNG" and 100 < width <= 1280 and 100 < height <= 1280 and width * height <= 1024 * 1024, f"picture of {width}x{height}")
    p("snapshot")
    p("click", ref=p.ref(r'button "×"'))
    p("click", ref=p.ref(r'button "9"'))
    p("click", ref=p.ref(r'button "="'))
    p.shows(r"\b81\b")
    p("click", x=1200, y=10, refused="outside")


def editor(program, name, app):
    def run(p, d, o):
        need(program)
        path = d.file(name)
        p("open_app", name=app, file=path)
        p("type", ref=p.ref(r"textbox"), text=TEXT)
        p.shows("你好，世界。日本語テキスト 한국어 Привет 🙂🚀")
        p("press_key", key="ctrl+s")
        saved(path, TEXT)
    run.__doc__ = f"Text of several scripts typed into {app} arrives in the file it saves."
    return run


def browse(p, d, o, page, text):
    """Opens a file in the Chromium of this desktop and waits until it shows the text."""
    if not o.chromium:
        raise Skip("no --chromium")
    d.install("Chromium", o.chromium, *CHROMIUM, "--user-data-dir=" + os.path.join(d.out, "chromium"))
    p("open_app", name="Chromium", file=page)
    p("wait_for", text=text, time=20)


def leave(p):
    """Closes the page of SIGN_IN: with the focus in its password field, no shortcut is pressed."""
    p("click", ref=p.ref('textbox "Name"'))
    p("press_key", key="ctrl+w")


def board(p, d, o, title, expected=""):
    browse(p, d, o, d.file(title + ".html", BOARD % (title, json.dumps(expected))), "Board")
    p("click", ref=p.ref('textbox "Board"'))


def keystrokes(p, d, o):
    """The same text by keystrokes, with Caps Lock on, and many characters no keyboard has."""
    need("xdotool", "xkbcomp")
    before = keyboard(d)
    many = "".join(chr(0x4E00 + 7 * i) for i in range(300))
    board(p, d, o, "Keystrokes", TEXT + many)
    subprocess.run(["xdotool", "key", "Caps_Lock"], env=d.env, check=True)
    p("type", text=TEXT)
    p("type", text=many)
    subprocess.run(["xdotool", "key", "Caps_Lock"], env=d.env, check=True)
    p("wait_for", text="as expected")
    check(keyboard(d) == before, "the keyboard is not what it was before")
    p("press_key", key="ctrl+a")
    p.shows(r"\[\d+ characters selected\]")
    p("press_key", key="ctrl+w")


def menus(p, d, o):
    """A menu, the dialog it opens (GTK 3 answers nothing about itself until that is closed), Escape, and menus left open."""
    need("mousepad", "gnome-calculator", "zenity")
    p("open_app", name="Mousepad", file=d.file("menus.txt", "one letter"))
    p("click", ref=p.ref(r'menuitem "File"'))
    p("click", ref=p.ref(r'menuitem "Open\.\.\."'))
    p.shows(r'^Window "Open File"')
    p("press_key", key="Escape")
    p.shows(r'^Window ".*menus\.txt - Mousepad"')
    check("same as before" not in p.text, "a dialog that closed is told as if nothing had happened")
    p("click", ref=p.ref(r'menuitem "Edit"'))
    p("press_key", key="Escape")
    # An open menu has the keyboard and the pointer to itself. It is closed when the work goes on elsewhere, as by a click there.
    p("click", ref=p.ref(r'menuitem "Document"'))
    p("click", ref=p.ref(r'menuitem "Tab Size"'))
    d.install("Question", "zenity", "--entry", "--title", "Question")
    p("open_app", name="Question")
    p("press_key", key="7")
    p.shows(r"textbox.*: 7$")
    p("press_key", key="Escape")
    p("open_app", name="Calculator")
    p("click", ref=p.ref(r'button "Main Menu"'))
    p("open_app", name="Mousepad")
    p("press_key", key="End")
    p("click", ref=p.ref(r'menuitem "Edit"'))
    p.shows(r'menuitem "Undo"')
    p("press_key", key="Escape")
    # In a window lower than the menu, whose last entries are outside of it.
    need("xdotool")
    subprocess.run(["xdotool", "search", "--name", r"menus\.txt - Mousepad", "windowsize", "%@", "500", "140"], env=d.env, check=True)
    p("snapshot")
    p("click", ref=p.ref(r'menuitem "Edit"'))
    p("click", ref=p.ref(r'menuitem "Preferences\.\.\."'))
    p.shows(r'^Window "Mousepad Preferences"')
    p("press_key", key="Escape")
    subprocess.run(["xdotool", "search", "--name", r"menus\.txt - Mousepad", "windowsize", "%@", "640", "480"], env=d.env, check=True)


def resized(p, d, o):
    """A window that changes its size while it is read: its elements are still clicked where they are."""
    need("mousepad", "xdotool")
    def xdotool(*command):
        return subprocess.run(["xdotool", *command], env=d.env, check=True, capture_output=True, text=True).stdout.split()
    p("open_app", name="Mousepad")
    window = xdotool("search", "--onlyvisible", "--name", " - Mousepad")[0]
    program = int(xdotool("getwindowpid", window)[0])
    os.kill(program, signal.SIGSTOP)  # so that the X server tells the size before, and the program the one after
    try:
        p.send({"tool": "snapshot", "arguments": {}})
        time.sleep(0.3)
        xdotool("windowsize", window, "500", "140")
        time.sleep(0.1)
    finally:
        os.kill(program, signal.SIGCONT)
    p.text = p.answer()["text"]
    p("click", ref=p.ref(r'menuitem "Edit"'))
    p.shows(r'menuitem "Undo"')
    p("press_key", key="Escape")
    xdotool("windowsize", window, "640", "480")


def long_text(p, d, o):
    """A long text: the part that shows, scrolling, a selection made by dragging."""
    need("mousepad")
    p("open_app", name="Mousepad", file=d.file("long.txt", "\n".join(f"line {i} of the letter" for i in range(1, 400))))
    p.shows(r"more characters below\)")
    p.shows(r"^ +line 5 of the letter$")
    p("scroll", direction="down", amount=20)
    p.shows(r"more characters above, [0-9,]+ below\)")
    check(not re.search(r"^ +line 5 of the letter$", p.text, re.M), "the text did not scroll")
    p("press_key", key="ctrl+End")
    p.shows(r"^ +line 399 of the letter$")
    p("press_key", key="ctrl+Home")
    p("take_screenshot", ref=p.ref(r"textbox"))
    p("drag", startX=5, startY=20, endX=400, endY=400)
    p.shows(r"\[\d+ characters selected\]")


def files(p, d, o):
    """A file manager's rows; a folder opens with a double click, a menu with the right button."""
    need("thunar")
    d.file("papers/plan.txt", "a plan")
    os.makedirs(os.path.join(d.home, "papers", "drafts"), exist_ok=True)
    p("open_app", name="thunar", file=os.path.join(d.home, "papers"))
    p.shows(r"1 folder \| 1 file")
    p("press_key", key="ctrl+2")  # its list view: the icons are not described
    p.shows(r"row .*: plan\.txt \| ")
    p("click", ref=p.ref(r": plan\.txt"), button="right")
    p.shows(r"- menu\b")
    p("press_key", key="Escape")
    p("click", ref=p.ref(r": drafts"), doubleClick=True)
    p.shows(r'^Window "drafts - Thunar"')
    for i in range(300):
        d.file(f"many/{i:03}.txt")
    p("open_app", name="thunar", file=os.path.join(d.home, "many"))
    p("press_key", key="ctrl+2")
    p.shows(r"row .*: 000\.txt \| ")
    p.shows(r"\(more below; scroll to see it\)")
    p("scroll", ref=p.ref(r": 000\.txt"), direction="down", amount=10)
    p.shows(r"\(more above and below; scroll to see it\)")
    check(not re.search(r": 000\.txt \| ", p.text), "a row that does not show is in the snapshot")


def launchers(p, d, o):
    """Only documents are opened: nothing that starts a program, whatever its name or a link's to it is, and none of the host's settings."""
    need("mousepad", "thunar")
    started = os.path.join(d.home, "started")
    d.file("letter.desktop", f"[Desktop Entry]\nType=Application\nName=Letter\nExec=touch {started}\n")
    d.file("package.deb", "a package")
    d.file(".tensorsharp/mcp-servers.json", "{}")
    script, marked = d.file("report", f"#!/bin/sh\ntouch {started}\n"), d.file("report.txt", f"#!/bin/sh\ntouch {started}\n")
    os.chmod(script, 0o755)
    os.chmod(marked, 0o755)
    for link, target in ("a letter.txt", "letter.desktop"), ("a report.txt", "report"), ("notes", ".tensorsharp"):
        os.symlink(target, os.path.join(d.home, link))
    for program in "Mousepad", "thunar":
        for file in "letter.desktop", "a letter.txt", "report", "report.txt", "a report.txt", "package.deb":
            p("open_app", name=program, file="~/" + file, refused="starts a program instead of being a document")
        for file in ".tensorsharp/mcp-servers.json", "notes/mcp-servers.json", "papers/../notes/mcp-servers.json", "notes":
            p("open_app", name=program, file="~/" + file, refused="settings of the program you are part of")
    p("open_app", name="thunar", file=d.file("papers/plan.txt", "a plan"), refused="opens only folders")
    p("open_app", name="Mousepad", file="~/papers/plan.txt")
    p.shows(r"textbox .*: a plan$")
    check(not os.path.exists(started), "a program was started")


def covered(p, d, o):
    """What is for the user only is in no picture of a window it lies over."""
    need("mousepad", "zenity", "wmctrl")
    p("open_app", name="Mousepad", file=d.file("covered.txt", "a letter"))
    subprocess.run(["wmctrl", "-r", "covered.txt", "-b", "add,maximized_vert,maximized_horz"], env=d.env, check=True)
    page = d.spawn("zenity", "--info", "--title", "TensorSharp Chat", "--text", "Allow this?")
    check(wait(lambda: "TensorSharp Chat" in p("list_apps")), "zenity did not open")
    p("take_screenshot", app="Mousepad")  # it comes to the front, so nothing is over it
    subprocess.run(["wmctrl", "-r", "TensorSharp Chat", "-b", "add,above"], env=d.env, check=True)
    def over():
        p.send({"tool": "take_screenshot", "arguments": {"app": "Mousepad"}})
        return "covers some of it, so no picture was taken" in p.answer()["text"]
    check(wait(over), "what lies over the window is in its picture")
    p("snapshot", app="Mousepad")
    page.terminate()
    check(wait(lambda: not over()), "the window is still covered")
    subprocess.run(["wmctrl", "-r", "covered.txt", "-b", "remove,maximized_vert,maximized_horz"], env=d.env, check=True)


def refusals(p, d, o):
    """What the tools leave alone: terminals, passwords, the host's own page; and mistakes in a call."""
    if shutil.which("xterm"):
        p("open_app", name="xterm", refused="outside the sandbox")
        d.spawn("xterm", "-T", "a shell")
        check(wait(lambda: "a shell" in p("list_apps")), "xterm did not open")
        p("snapshot", app="xterm")
        p("type", app="xterm", text="echo hello\n", refused="outside the sandbox")
        p("press_key", app="xterm", key="Enter", refused="outside the sandbox")
        p("scroll", app="xterm", direction="up")
    need("zenity", "xdotool")
    dialog = d.spawn("zenity", "--password", "--title", "A secret", stdout=subprocess.PIPE, text=True)
    check(wait(lambda: "A secret" in p("list_apps")), "zenity did not open")
    p("snapshot", app="A secret")
    field = p.ref(r"textbox.*\[password\]")
    p("type", ref=field, text=SECRET, refused="Only the user types passwords")
    p("type", app="A secret", text=SECRET, submit=True, refused="Only the user types passwords")
    check(dialog.poll() is None, "the password was sent")
    subprocess.run(["xdotool", "type", "a password"], env=d.env, check=True)
    p("snapshot", app="A secret")
    p.shows(r"textbox \[password\] \[focused\] \[ref=e\d+\]$")
    p("press_key", app="A secret", key="a", refused="Only the user types passwords")
    p("press_key", app="A secret", key="ctrl+v", refused="Only the user types passwords")
    check("a password" not in p.text, "the password is in the snapshot")
    p("press_key", app="A secret", key="Enter")
    check(wait(lambda: dialog.poll() is not None), "the dialog did not close")
    check(dialog.stdout.read() == "a password\n", "the user's password was changed")
    check(wait(lambda: "A secret" not in p("list_apps")), "the dialog is still there")
    p("click", ref=field, refused="no longer there")
    page = d.spawn("zenity", "--info", "--title", "TensorSharp Chat", "--text", "Allow this?")
    check(wait(lambda: "TensorSharp Chat" in p("list_apps")), "zenity did not open")
    check(re.search(r'"TensorSharp Chat" \(only for the user\)', p("list_apps")), "the host's page is not marked")
    p("snapshot", app="TensorSharp Chat", refused="only")
    p("press_key", app="TensorSharp Chat", key="Enter", refused="only")
    check(page.poll() is None, "the host's page was answered")
    page.terminate()
    p("click", ref="e99999", refused="A ref looks like")
    p("click", refused="ref of an element")
    p("press_key", key="hello", refused="To write text, use type")


def cancelled(p, d, o):
    """A cancelled call ends at once and leaves no key down."""
    board(p, d, o, "Cancelled", "abc 你好")
    answer = p("wait_for", text="never there", time=60, cancel=500)
    check(answer.get("canceled") and answer["ms"] < 1500, f"wait_for: {answer}")
    answer = p("type", text="".join(chr(0x4E00 + i) for i in range(5000)), cancel=600)
    check(answer.get("canceled") and answer["ms"] < 1500, f"type: {answer}")
    p("press_key", key="ctrl+a")
    p("type", text="abc 你好")
    p("wait_for", text="as expected")
    p("press_key", key="ctrl+w")


def broken(p, d, o):
    """The connection to the X server breaks while a key or a button is down: over a new one that comes up, and the keyboard is what it was."""
    need("xdotool", "xkbcomp")
    board(p, d, o, "Broken", "abc 你好")
    relay = Relay(d.env["DISPLAY"])
    other = Probe(o.probe, d, p.calls, "relayed", {"DISPLAY": relay.display})
    try:
        other("snapshot", app="Broken")
        field = other.ref('textbox "Board"')
        subprocess.run(["xdotool", "key", "Caps_Lock"], env=d.env, check=True)
        before = keyboard(d)
        for left, tool, arguments in ((2, "press_key", {"key": "ctrl+a"}), (1, "press_key", {"key": "好"}), (1, "click", {"ref": field}),
                                      (1, "type", {"text": "ABC"}), (50, "type", {"text": "天地玄黄宇宙洪荒" * 10})):
            relay.left = left
            other(tool, **arguments, refused="connection to the desktop was lost")
            # A window manager that is busy keeps back what comes after a click.
            check(wait(lambda: keyboard(d) == before, 5), f"the keyboard is not what it was before {tool} {arguments}")
        subprocess.run(["xdotool", "key", "Caps_Lock"], env=d.env, check=True)
        other("press_key", key="ctrl+a")
        other("type", text="abc 你好")
        other("wait_for", text="as expected")
    finally:
        other.close()
        relay.close()
    p("press_key", key="ctrl+w")


def interrupted(p, d, o):
    """A password dialog that comes to the front while a text is typed gets nothing of it."""
    need("zenity", "xdotool")
    def xdotool(*command):
        return subprocess.run(["xdotool", *command], env=d.env, check=True, capture_output=True, text=True).stdout
    dialog = d.spawn("zenity", "--password", "--title", "A secret", stdout=subprocess.PIPE, text=True)
    check(wait(lambda: "A secret" in p("list_apps")), "zenity did not open")
    secret = xdotool("search", "--name", "A secret").split()[0]
    board(p, d, o, "Interrupted")
    p.send({"tool": "type", "arguments": {"text": "all work and no play " * 3000}})
    time.sleep(0.5)
    # Not by asking the window manager: some look at each key's trace on the browser's window first, and come too late.
    xdotool("windowfocus", "--sync", secret)
    answer = p.answer()
    check(not answer["ok"] and "came to the front in place of Chromium" in answer["text"], f"{answer}")
    xdotool("key", "x", "Return")
    check(dialog.wait(30) == 0 and dialog.stdout.read() == "x\n", "the dialog got some of the text")
    check(wait(lambda: "Interrupted" in xdotool("getwindowfocus", "getwindowname")), "the browser does not get the keyboard back")
    p("snapshot", app="Interrupted")
    p.shows(r"all work and no play")
    p("press_key", key="ctrl+w")


def taken(p, d, o):
    """A launcher and the lock of the screen take the keyboard without the focus, and get none of the keys."""
    need("dmenu", "i3lock", "xdotool")
    board(p, d, o, "Taken")
    p.send({"tool": "type", "arguments": {"text": "all work and no play " * 3000}})
    time.sleep(0.5)
    launcher = d.spawn("dmenu", stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True)
    answer = p.answer()
    # It takes the keyboard before it has a window, so its name may be missing here.
    check(not answer["ok"] and "came to the front in place of Chromium" in answer["text"], f"{answer}")
    p("press_key", key="Enter", refused="dmenu came to the front")
    subprocess.run(["xdotool", "key", "x", "Return"], env=d.env, check=True)
    check(launcher.wait(30) == 0 and launcher.stdout.read() == "x\n", "the launcher got some of the keys")
    p("press_key", key="End")
    lock = d.spawn("i3lock", "--nofork", "--color=204060")

    def locked():
        p.send({"tool": "list_apps"})
        return "The screen is locked" in p.answer()["text"]
    check(wait(locked), "the lock is not noticed")
    p("press_key", key="x", refused="The screen is locked")
    p("snapshot", refused="The screen is locked")
    check(lock.poll() is None, "the lock ended")
    lock.terminate()
    check(wait(lambda: not locked()), "the lock is still there")
    p("press_key", key="ctrl+w")


def turns(p, d, o):
    """Two hosts and several calls at once: one action after the other."""
    board(p, d, o, "Turns")
    other = Probe(o.probe, d, p.calls, "second-probe")
    try:
        texts = {p: "一二三四五六七八九十" * 6, other: "abcdefghij" * 6}
        for probe, text in texts.items():
            probe.send({"tool": "type", "arguments": {"app": "Chromium", "text": text}})
        check(all(probe.answer()["ok"] for probe in texts), "a call failed")
        p.send({"batch": [{"tool": tool, "arguments": {"app": "Chromium"}} for tool in ("snapshot", "take_screenshot") * 4]})
        check(all(one["ok"] for one in p.answer()), "a call of the batch failed")
    finally:
        other.close()
    content = re.search(r'textbox "Board".*: (.*)$', p("snapshot"), re.M)[1]
    check(content in ("".join(texts.values()), "".join(reversed(texts.values()))), f"the texts are mixed: {content}")
    p("press_key", key="ctrl+w")


def fields(p, d, o):
    """One-line fields of GTK 4 and Qt: the text replaces what is there; without a ref it goes in at the cursor."""
    need("zenity", "featherpad")
    dialog = d.spawn("zenity", "--entry", "--title", "A name", "--text", "Your name", "--entry-text", "Bob", stdout=subprocess.PIPE, text=True)
    check(wait(lambda: "A name" in p("list_apps")), "zenity did not open")
    p("snapshot", app="A name")
    p("type", ref=p.ref(r"textbox .*: Bob$"), text="Ada\n陳")  # one line, so the line break is a space
    p.shows(r"textbox .*: Ada 陳$")
    p("press_key", key="Home")
    p("type", text="Dr. ", submit=True)
    check(wait(lambda: dialog.poll() is not None), "Enter did not close the dialog")
    check(dialog.stdout.read() == "Dr. Ada 陳\n", "the dialog has another text")
    p("open_app", name="featherpad", file=d.file("find.txt", "one two two"))
    p("type", ref=p.ref(r'textbox "Search'), text="two")
    p("type", ref=p.ref(r'textbox "Search'), text="one")
    p.shows(r'textbox "Search.*: one$')


def table(p, d, o):
    """A spreadsheet: the tabs and line breaks of a text go on to other cells."""
    need("gnumeric")
    p("open_app", name="Gnumeric", file=d.file("table.csv", "Item,Price\nTea,3.5\n"))
    p("press_key", key="ArrowDown")
    p("press_key", key="ArrowDown")
    p("type", text="Cake\t4.2\nMilk\t1.1\n")
    # The bar above the sheet names a cell and tells what it holds.
    for key, cell, value in ("ctrl+End", "B4", "1.1"), ("ArrowUp", "B3", "4.2"), ("ArrowLeft", "A3", "Cake"):
        p("press_key", key=key)
        p.shows(rf"textbox.*: {cell}$")
        p.shows(rf"textbox.*: {re.escape(value)}$")


def waiting(p, d, o):
    """wait_for sees a text that comes later, and one that goes."""
    need("zenity")
    progress = d.spawn("zenity", "--progress", "--title", "A job", "--text", "Preparing", stdin=subprocess.PIPE, text=True)
    check(wait(lambda: "A job" in p("list_apps")), "zenity did not open")
    p.send({"tool": "wait_for", "arguments": {"app": "A job", "text": "Almost done", "time": 20}})
    time.sleep(1.5)
    progress.stdin.write("70\n# Almost done\n")
    progress.stdin.flush()
    answer = p.answer()
    check(answer["ok"] and answer["ms"] > 1000, f"{answer}")
    p("wait_for", app="A job", textGone="Preparing")
    p("wait_for", app="A job", text="never there", time=1, refused="did not appear within 1 s")
    progress.terminate()


def enlarged(p, d, o):
    """Programs that draw themselves larger still get their clicks."""
    need("kcalc")
    d.spawn("kcalc", env={"QT_SCALE_FACTOR": "1.5"})
    check(wait(lambda: "KCalc" in p("list_apps")), "KCalc did not open")
    p("snapshot", app="kcalc")
    for key in "6×7=":
        p("click", ref=p.ref(rf'button "{key}"'))
    p.shows(r'"42"|: 42$')
    p("type", text="6*9", submit=True)
    p.shows(r'"54"|: 54$')
    need("mousepad")
    d.spawn("mousepad", "--disable-server", d.file("large.txt", "large letters"), env={"GDK_SCALE": "2"})
    check(wait(lambda: "large.txt" in p("list_apps")), "the second Mousepad did not open")
    # At once: until mutter shows the new window, it would give a click there to the one below.
    p("snapshot", app="large.txt")
    p("click", ref=p.ref(r'menuitem "Search"'))
    p.shows(r'menuitem "Find')
    p("press_key", key="Escape")


def browser(p, d, o):
    """A page in Chromium: fields, a list, a table, scrolling, its password field, and one that does not describe itself."""
    page = d.file("page.html", PAGE)
    browse(p, d, o, page, "Fill in the form")
    p("type", ref=p.ref(r'textbox "Name"'), text="Ada 陳")
    p("click", ref=p.ref(r'checkbox "Newsletter"'))
    p("click", ref=p.ref(r'combobox "Size"'))
    p("click", ref=p.ref(r'(option|menuitem) "Large"'))
    p.shows(r'combobox "Size".*: Large$')
    p("type", ref=p.ref(r'textbox "Password"'), text=SECRET, refused="Only the user types passwords")
    p("type", ref=p.ref(r'textbox "Name"'), text="Ada\t" + SECRET, refused="a tab among them leaves the field")
    check("hunter2" not in p("snapshot"), "the password is in the snapshot")
    p("click", ref=p.ref(r'button "Send"'))
    p.shows(r'status "Thanks, Ada 陳 \(Large\)"$')
    p.shows(r"- row: Tea \| 3\.50$")
    check("Far below" not in p.text, "what is below the window is in the snapshot")
    p.shows(r"\(more below; scroll to see it\)")
    p("scroll", direction="down", amount=50)
    p("wait_for", text="Far below")  # on a busy machine the browser is still scrolling when the answer comes
    p.shows(r"\(more above; scroll to see it\)")
    long_page = d.file("long.html", "<!doctype html><meta charset=utf-8><title>A long page</title>" + "".join(f"<p>Paragraph {i}</p>" for i in range(6000)))
    p("type", ref=p.ref(r'textbox "Address'), text="file://" + long_page, submit=True)
    p("wait_for", text="Paragraph 3")
    p("scroll", ref=p.ref(r'document "A long page"'), direction="down", amount=50)
    p.shows(r"\(more above and below; scroll to see it\)")
    numbers = [int(number) for number in re.findall(r'"Paragraph (\d+)"', p.text)]
    check(numbers and numbers[0] > 20 and numbers == list(range(numbers[0], numbers[0] + len(numbers))), f"paragraphs {numbers}")
    p("press_key", key="ctrl+w")
    check(wait(lambda: "A long page" not in p("list_apps")), "Chromium is still there")
    chrome = d.spawn(o.chromium, *CHROMIUM, "--user-data-dir=" + os.path.join(d.out, "chromium-2"), page)
    check(wait(lambda: "Order form" in p("list_apps")), "Chromium did not open the page again")
    time.sleep(2)
    p("snapshot", app="Order form")
    p.shows(r"--force-renderer-accessibility")
    p("type", app="Order form", text="Ada", refused="nothing was typed into it: .* describes its windows only when")
    chrome.terminate()


def chat(p, d, o):
    """The line breaks of a text do not send it; submit does, when all of it is there."""
    browse(p, d, o, d.file("chat.html", CHAT), "Message")
    p("type", ref=p.ref('textbox "Message"'), text="Dear Ada,\nI am late.")
    p.shows(r"I am late\.")
    check("Sent" not in p.text, "the first line was sent")
    p("type", text="\nBob", submit=True)
    p.shows(r'status "Sent: Dear Ada, / I am late\. / Bob"$')
    p("type", ref=p.ref('textbox "Search"'), text="tea\nand cake")
    p.shows(r'textbox "Search".*: tea and cake$')
    check("Searched" not in p.text, "a line break sent the form")
    p("press_key", key="Enter")
    p.shows(r'status "Searched: tea and cake"$')
    p("press_key", key="ctrl+w")


def out_of_sight(p, d, o):
    """A password field that is scrolled away still has the keyboard, so nothing is typed, although the browser's address says that it has it."""
    page = d.file("sign-in.html", SIGN_IN)
    browse(p, d, o, page, "Password")
    p("type", ref=p.ref('textbox "Address'), text="file://" + page, submit=True)
    p("wait_for", text="Password")
    p("click", ref=p.ref('textbox "Password"'))
    p("scroll", direction="down", amount=50)
    p("wait_for", text="Far below")
    check('textbox "Password"' not in p.text, "the field did not scroll away")
    p("type", text="abc", refused=PASSWORDS)
    for key in "a", "ctrl+v", "ctrl+a":
        p("press_key", key=key, refused=PASSWORDS)
    p("scroll", direction="up", amount=50)
    p("wait_for", text="Name")
    check("another one" not in p.text, "the password was changed")
    leave(p)


def ways_round(p, d, o):
    """The browser's menu, the pointer's other buttons, a page's button and "Show password" do nothing with a password that typing may not, nor with a terminal."""
    browse(p, d, o, d.file("sign-in.html", SIGN_IN), "Password")
    p("type", ref=p.ref('textbox "Name"'), text="stolen words")
    for key in "ctrl+a", "ctrl+c":
        p("press_key", key=key)
    for field, reason in ('textbox "Password"', PASSWORDS), ('textbox "Terminal input"', "outside the sandbox"):
        p("click", ref=p.ref(field))
        p("press_key", key="ctrl+v", refused=reason)
        for how in {"button": "right"}, {"button": "middle"}, {"doubleClick": True}:
            p("click", ref=p.ref(field), **how, refused=reason)
        p("click", ref=p.ref('button "Paste"'), refused=reason)
        p("click", ref=p.ref('button "Chromium"'))
        p("click", ref=p.ref('menuitem "(Find|Print)'), refused=reason + ".*close it with Escape")
        p("press_key", key="Escape")
        check("menuitem" not in p.text, "the menu is still open")
    p("click", ref=p.ref('button "Show"'))
    check("hunter2" not in p("wait_for", time=1), "the password is told once it shows")
    field = p.ref(r'textbox "Password".*\[password\]')
    p("take_screenshot", ref=field)
    check(black(p.screenshots()[-1]), "the password that shows is in the picture")
    p("type", ref=field, text="abc", refused=PASSWORDS)
    p("click", ref=p.ref('textbox "Name"'))
    p("click", ref=p.ref('button "Paste"'))
    p.shows('status "Pasted"')
    leave(p)


def moved(p, d, o):
    """The focus is looked at when the keys are sent: a page gives it to its password field as its window comes to the front, or before the Enter."""
    need("mousepad")
    browse(p, d, o, d.file("sign-in.html", SIGN_IN), "Password")
    check("but Enter was not pressed. That is a password field" in p("type", ref=p.ref('textbox "Name"'), text="Ada", submit=True), p.text)
    p("wait_for", time=1)
    check("Sent" not in p.text, "Enter was pressed in the password field")
    p("type", ref=p.ref('textbox "Name"'), text="Bob")
    for tool, arguments in ("type", {"text": "abc"}), ("press_key", {"key": "a"}):
        p("open_app", name="Mousepad")
        p(tool, app="Chromium", **arguments, refused=PASSWORDS)
        p("click", ref=p.ref('textbox "Name"'))
    check("another one" not in p("wait_for", time=1), "the password was changed")
    leave(p)


def own_page(p, d, o):
    """The host's own page, by its address: under any title, and in a frame of another page. And the browser's page of stored passwords."""
    class Page(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(b"<!doctype html><title>Settings</title><button>Add a server</button>")

        def log_message(self, *_):
            pass
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Page)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f"http://localhost:{server.server_port}/"
    own = Probe(o.probe, d, p.calls, "own-page", options=["--page", f"http://127.0.0.1:{server.server_port}"])
    def left_alone():
        for tool, arguments in ("snapshot", {}), ("take_screenshot", {}), ("scroll", {"direction": "down"}), ("type", {"text": "x"}), ("press_key", {"key": "Enter"}):
            own(tool, app="Chromium", **arguments, refused="shows the page of the program you are part of")
    try:
        other = d.file("shopping.html", f"<!doctype html><title>Shopping</title><h1>Shopping</h1><iframe src={address}></iframe>")
        browse(p, d, o, other, "Add a server")
        left_alone()
        text = own("open_app", name="Chromium", file=other)
        check("Add a server" not in text and "shows the page of the program you are part of" in text, text)
        p("snapshot", app="Chromium")
        p("type", ref=p.ref('textbox "Address'), text=address + "api/mcp", submit=True)
        p("wait_for", text="Settings")
        p.shows('button "Add a server"')
        left_alone()
        p("type", ref=p.ref('textbox "Address'), text="chrome://password-manager/passwords", submit=True)
        p("wait_for", text="Saved passwords", refused="shows the passwords it keeps")
        browse(p, d, o, d.file("milk.html", "<!doctype html><title>Milk</title><h1>Milk</h1>"), "Milk")
        own("snapshot", app="Chromium")
        own.shows('heading "Milk"')
    finally:
        own.close()
        server.shutdown()


def sessions(p, d, o):
    """Hosts outside of the session, without a window manager, without a desktop, and on Wayland."""
    outside = Probe(o.probe, d, p.calls, "outside", {"DBUS_SESSION_BUS_ADDRESS": "unix:path=/nonexistent"})
    try:
        need("mousepad")
        # The first program that is read starts the accessibility bus, as a desktop does by itself.
        p("open_app", name="Mousepad")
        p.shows(r"textbox")
        outside("open_app", name="Mousepad")
        outside.shows(r"textbox")
    finally:
        outside.close()
    bare = Probe(o.probe, d, p.calls, "bare", {"DISPLAY": d.display()})
    try:
        bare("list_apps", refused="No window manager")
    finally:
        bare.close()
    for env, reason in (({"DISPLAY": ""}, "DISPLAY is not set"), ({"WAYLAND_DISPLAY": "wayland-0"}, "Wayland")):
        run = subprocess.run(["dotnet", o.probe], env={**d.env, **env}, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        check(run.returncode == 2 and reason in run.stdout, f"{env}: {run.returncode} {run.stdout}")


def quiet(p, d, o):
    """The log names tools and programs, not what was typed or shown."""
    with open(p.log, encoding="utf-8") as file:
        log = file.read()
    check(re.search(r"computer\.tool tool=type app=\S+ ok=", log), "the log has no line about type")
    for private in ("Ada", "你好", "hunter2", SECRET, "letter.txt"):
        check(private not in log, f"the log holds {private!r}")


CHECKS = [programs, buttons, points, editor("mousepad", "gtk3.txt", "Mousepad"), editor("gnome-text-editor", "gtk4.txt", "Text Editor"),
          editor("featherpad", "qt.txt", "FeatherPad"), keystrokes, menus, resized, long_text, files, launchers, fields, table, refusals, covered,
          cancelled, broken, interrupted, taken, turns, waiting, enlarged, browser, chat, out_of_sight, ways_round, moved, own_page, sessions, quiet]


def need(*programs):
    for program in programs:
        if not shutil.which(program):
            raise Skip(f"{program} is not installed")


def summary(calls):
    """The middle and the largest time and size of the calls of each tool, and the sizes of the programs' snapshots."""
    def middle(values):
        values = sorted(values)
        return {"calls": len(values), "median": values[len(values) // 2], "max": values[-1]}
    good = [call for call in calls if call["ok"]]
    return {
        "ms": {tool: middle([call["ms"] for call in good if call["tool"] == tool]) for tool in sorted({call["tool"] for call in good})},
        "chars": {window: middle([call["chars"] for call in good if call["window"] == window]) for window in sorted({call["window"] for call in good if call["window"]})},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--probe", required=True, help="ComputerProbe.dll")
    parser.add_argument("--out", required=True)
    parser.add_argument("--chromium", help="a Chromium or Chrome program for the browser checks")
    parser.add_argument("--size", default="1280x800")
    parser.add_argument("--window-manager", default="openbox", help="another one's command, such as 'mutter --x11' or xfwm4")
    parser.add_argument("--only", help="run the checks whose name matches this expression")
    parser.add_argument("--keep", action="store_true", help="leave the desktop running")
    options = parser.parse_args()
    options.probe, out = os.path.abspath(options.probe), os.path.abspath(options.out)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    desktop = Desktop(out, options.size, options.window_manager)
    results, calls = [], []
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))
    try:
        desktop.start()
        probe = Probe(options.probe, desktop, calls)
        wait(lambda: managed(probe))
        for run in CHECKS:
            what = " ".join(run.__doc__.split())
            if options.only and not re.search(options.only, what + " " + run.__name__, re.I):
                continue
            begin, detail = time.time(), ""
            try:
                run(probe, desktop, options)
                verdict = "PASS"
            except Skip as skip:
                verdict, detail = "SKIP", str(skip)
            except (AssertionError, subprocess.TimeoutExpired) as failure:
                verdict, detail = "FAIL", str(failure)
                try:
                    probe("take_screenshot")
                    detail += f"\n     It looked like {probe.screenshots()[-1]}"
                except AssertionError:
                    pass
            results.append({"check": what, "verdict": verdict, "seconds": round(time.time() - begin, 1), "detail": detail})
            print(f"{verdict} {results[-1]['seconds']:6.1f} s  {what}" + (f"\n     {detail}" if detail else ""), flush=True)
        probe.close()
    finally:
        if options.keep:
            print("\n".join(f"export {name}='{desktop.env[name]}'" for name in ("DISPLAY", "DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR", "HOME")))
            print("ends with: kill " + " ".join(str(process.pid) for process in desktop.processes if process.poll() is None))
        else:
            desktop.stop()
    report = {"results": results, **summary(calls), "calls": calls}
    with open(os.path.join(out, "result.json"), "w", encoding="utf-8") as file:
        json.dump(report, file, indent=1, ensure_ascii=False)
    for tool, times in report["ms"].items():
        print(f"{tool:16} {times['calls']:4} calls, median {times['median']} ms, at most {times['max']} ms")
    for window, sizes in report["chars"].items():
        print(f"{window:24} {sizes['calls']:4} answers, median {sizes['median']} characters, at most {sizes['max']}")
    print(f"{sum('again' in call for call in calls)} more looks were needed until a window showed what an action led to")
    verdicts = [result["verdict"] for result in results]
    print(", ".join(f"{verdicts.count(verdict)} {verdict}" for verdict in ("PASS", "FAIL", "SKIP")))
    return 1 if "FAIL" in verdicts else 0


if __name__ == "__main__":
    sys.exit(main())
