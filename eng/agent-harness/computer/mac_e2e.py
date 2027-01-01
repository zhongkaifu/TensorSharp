#!/usr/bin/env python3
# Copyright (c) Zhongkai Fu. All rights reserved.
# Licensed under the BSD-3-Clause license in the repository root.
"""
End-to-end checks of the catalog's computer server on a Mac, without a model.

A Mac has one desktop, and that is its user's. So this opens a window of its own (ToolPad.swift beside this file, compiled
at the start) and Apple's Calculator, TextEdit and System Settings where they are not running already, and uses them with
the server's tools on the path an agent's calls take: eng/ComputerProbe turns the server on as `--mcp computer` does and
calls it through the MCP tool host. What the tools report is compared with what the programs did: what the window holds, a
file that was saved, a result that is shown. A check that cannot run is SKIP, which is not a pass.

  dotnet build eng/ComputerProbe -c Release
  mac_e2e.py --probe eng/ComputerProbe/bin/Release/net11.0/ComputerProbe.dll --out <dir> [--only <regex>]

Start it in a terminal that may use the Mac: docs/computer_use.md names the two permissions, the second of which only the
check of pictures needs. It takes the screen, the pointer and the keyboard for about a minute. It stops before its next
step when somebody else uses them, and ends the programs it has opened. Needs swiftc (the command line tools of Xcode).

Titles of other windows are neither printed nor kept. Results: <out>/result.json, with the time and the size of every call;
the exit code is 1 when a check failed, 3 when somebody was using the Mac.

Only the Python standard library is used.
"""
import argparse
import ctypes
import json
import os
import plistlib
import re
import shutil
import signal
import subprocess
import sys
import time

from computer_e2e import PASSWORDS, TEXT, Probe, Skip, check, summary, wait

SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ToolPad.swift")


class SomebodyIsThere(Exception):
    """The mouse or the keyboard was used between two calls of the tools."""


class Mac:
    """What this run may use: its own window, and the programs that were not running before."""

    def __init__(self, out):
        # What the tools look for by its name is looked for in a home folder of this run.
        self.out, self.home = out, os.path.join(out, "home")
        self.env = {**os.environ, "CFFIXED_USER_HOME": self.home}
        self.state, self.opened, self.pad = os.path.join(out, "toolpad.json"), [], None
        graphics = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
        self.since = graphics.CGEventSourceSecondsSinceLastEventType
        self.since.restype, self.since.argtypes = ctypes.c_double, [ctypes.c_int32, ctypes.c_uint32]

    def idle(self):
        """Seconds since the last input, the tools' own included."""
        hardware, anything = 1, 0xFFFFFFFF
        return self.since(hardware, anything)

    def start(self):
        for folder in "Desktop", "Documents", "Downloads":
            os.makedirs(os.path.join(self.home, folder))
        contents = os.path.join(self.out, "Tool Pad.app", "Contents")
        os.makedirs(os.path.join(contents, "MacOS"))
        with open(os.path.join(contents, "Info.plist"), "wb") as file:
            plistlib.dump({"CFBundleIdentifier": "dev.tensorsharp.toolpad", "CFBundleName": "Tool Pad", "CFBundleExecutable": "toolpad",
                           "CFBundlePackageType": "APPL", "NSHighResolutionCapable": True}, file)
        program = os.path.join(contents, "MacOS", "toolpad")
        subprocess.run(["swiftc", "-O", "-o", program, SOURCE], check=True)
        check(not running("toolpad"), "a Tool Pad is open already")
        self.pad = subprocess.Popen([program], env={**self.env, "TOOLPAD_STATE": self.state})
        check(wait(lambda: os.path.exists(self.state)), "Tool Pad did not start")
        time.sleep(1)

    def holds(self, name, value):
        """Waits until the window holds that value."""
        check(wait(lambda: self.pad_state()[name] == value, 10), f"{name} is {self.pad_state()[name]!r}, not {value!r}")

    def pad_state(self):
        with open(self.state, encoding="utf-8") as file:
            return json.load(file)

    def own(self, name):
        """That program, unless it may be in somebody's use."""
        if name not in self.opened:
            if running(name):
                raise Skip(f"{name} is open: it may be the user's")
            self.opened.append(name)

    def stop(self):
        if self.pad:
            self.pad.terminate()
        for name in self.opened:
            for process in running(name):
                os.kill(process, signal.SIGTERM)


class MacProbe(Probe):
    def __init__(self, dll, mac, calls):
        super().__init__(dll, mac, calls)
        self.mac, self.answered = mac, time.time()

    def send(self, request):
        if self.mac.idle() < time.time() - self.answered - 0.25:
            raise SomebodyIsThere()
        super().send(request)

    def answer(self):
        answer = super().answer()
        self.answered = time.time()
        return answer


def running(name):
    return [int(process) for process in subprocess.run(["pgrep", "-x", name], capture_output=True, text=True).stdout.split()]


def read(path):
    with open(path, encoding="utf-8") as file:
        return file.read()


# ---------------------------------------------------------------------- the checks, in this order

def programs(p, mac):
    """Programs are listed and opened by name; what runs what is typed is not opened."""
    check("Tool Pad" in p("list_apps"), "Tool Pad is not listed")
    p("open_app", name="tool pad")
    p.shows(r'^Window "Tool Pad" of Tool Pad:$')
    check("Calculator" in p("list_apps", installed=True), "Calculator is not among the programs that can be opened")
    p("open_app", name="No Such Program", refused="There is no program")
    if not running("Script Editor"):
        p("open_app", name="Script Editor", refused="outside the sandbox")
        check(not running("Script Editor"), "Script Editor was opened")


def form(p, mac):
    """A form: text in other scripts, a check box, a menu of choices, a button."""
    p("open_app", name="Tool Pad")
    for name in "Ada 你好 🙂", "Bob":
        p("type", ref=p.ref(r'textbox "Name"'), text=name)
        mac.holds("name", name)
    p("click", ref=p.ref(r'checkbox "Newsletter"'))
    mac.holds("news", False)
    p("click", ref=p.ref(r"(combobox|button|popup).*Small"))
    p("click", ref=p.ref(r'menuitem.*"Large"'))
    mac.holds("size", "Large")
    p("click", ref=p.ref(r'button "Send"'))
    mac.holds("sent", ["Thanks, Bob (Large)"])
    p.shows(r"Thanks, Bob \(Large\)")


def passwords(p, mac):
    """A password is not read, and nothing is typed or pasted over it."""
    p("open_app", name="Tool Pad")
    check("hunter2" not in p.text, "the password is in the snapshot")
    field = p.ref(r'textbox "Password".*\[password\]')
    p("type", ref=field, text="another", refused=PASSWORDS)
    p("click", ref=field)
    for key in "a", "cmd+v":
        p("press_key", key=key, refused=PASSWORDS)
    check(mac.pad_state()["passwordIsTheSame"], "the password was changed")
    p("press_key", key="Tab")


def notes(p, mac):
    """Long text in many scripts, the shortcuts before and after keys beside the letters, and the clipboard stays as it was."""
    before = subprocess.run(["pbpaste"], capture_output=True).stdout
    p("open_app", name="Tool Pad")
    p("click", ref=p.ref(r'textbox "Notes"'))
    p("press_key", key="cmd+a")
    p("press_key", key="Delete")
    mac.holds("notes", "")
    p("type", ref=p.ref(r'textbox "Notes"'), text=TEXT)
    mac.holds("notes", TEXT)
    for key in "ArrowUp", "End", "PageDown":
        p("press_key", key=key)
        p("press_key", key="cmd+a")
        p.shows(r'textbox "Notes".*characters selected')
    p("press_key", key="cmd+s")
    saved = mac.state + ".notes.txt"
    check(wait(lambda: os.path.exists(saved) and read(saved) == TEXT, 10), "the notes were not saved as they were typed")
    p.shows("Notes saved")
    check(subprocess.run(["pbpaste"], capture_output=True).stdout == before, "the clipboard is not what it was")


def table(p, mac):
    """A table of 300 rows: those that show, a click, a double click, scrolling."""
    p("open_app", name="Tool Pad")
    check("item 200" not in p.text, "a row that does not show is in the snapshot")
    p("click", ref=p.ref(r"row .*: item 003"))
    mac.holds("picked", 3)
    p("click", ref=p.ref(r"row .*: item 005"), doubleClick=True)
    mac.holds("opened", 5)
    p("scroll", ref=p.ref(r"row .*: item 005"), direction="down", amount=20)
    check(wait(lambda: ": item 003" not in p("snapshot", app="Tool Pad"), 10), "the table did not scroll")
    p.shows(r"row .*: item \d+")


def menus(p, mac):
    """A command of the menu bar, and a sheet with its button."""
    saved = mac.state + ".notes.txt"
    if os.path.exists(saved):
        os.unlink(saved)
    p("open_app", name="Tool Pad")
    p("click", ref=p.ref(r'menuitem "File"'))
    p("click", ref=p.ref(r'menuitem "Save Notes'))
    check(wait(lambda: os.path.exists(saved), 10), "the menu's command did nothing")
    p("click", ref=p.ref(r'menuitem "Tool Pad"'))
    p("click", ref=p.ref(r'menuitem "About Tool Pad'))
    p("click", ref=p.ref(r'button "Fine"'))
    check(wait(lambda: "about closed" in mac.pad_state()["sent"], 10), "the sheet is still open")


def points(p, mac):
    """A picture of a window, a click and a drag at points of it."""
    p("open_app", name="Tool Pad")
    try:
        p("take_screenshot")
    except AssertionError as failure:
        if "pictures of the screen" in str(failure):
            raise Skip("macOS lets this terminal take no pictures: Screen Recording")
        raise
    # The window with its title bar is 760 x 592 points, the red square's middle at 585, 467.
    x, y = 1000 * 585 / 760, 1000 * 467 / 592
    p("click", x=x, y=y)
    check(wait(lambda: mac.pad_state()["drawn"], 10), "the click did not arrive")
    at = [float(number) for number in mac.pad_state()["drawn"][-1].split()[1:3]]
    check(abs(at[0] - 145) < 4 and abs(at[1] - 95) < 4, f"the click came to {at}, not to 145, 95")
    p("take_screenshot")
    p("drag", startX=x - 100, startY=y - 50, endX=x + 100, endY=y + 50)
    check(wait(lambda: mac.pad_state()["drawn"][-1].startswith("drag"), 10), f"no drag arrived: {mac.pad_state()['drawn']}")


def calculator(p, mac):
    """Apple's Calculator, by the keyboard and by its buttons."""
    mac.own("Calculator")
    p("open_app", name="Calculator")
    p("type", text="2340*0.175=")
    p.shows(r"409[.,]5|four hundred nine point five")  # macOS 27 describes the display in words
    p("press_key", key="Escape")
    for key in "7", "(Multiply|×)", "8", "(Equals|=)":
        p("click", ref=p.ref(rf'button "{key}"'))
    p.shows(r"\b56\b|fifty-six")


def editor(p, mac):
    """Apple's TextEdit: a file that is found by its name, a line added at its end, and saved."""
    mac.own("TextEdit")
    file = os.path.join(mac.home, "Documents", "Shopping list.txt")
    with open(file, "w", encoding="utf-8") as new:
        new.write("Milk\nBread\n")
    p("open_app", name="TextEdit", file="shopping list")
    check(f"Opened TextEdit with {file}." in p.text, f"another file was opened: {p.text.splitlines()[0]}")
    p.shows(r'^Window "Shopping list.*" of TextEdit:$')
    p("click", ref=p.ref("textbox"))
    p("press_key", key="cmd+ArrowDown")
    p("type", text="Eggs 鸡蛋\n")
    p("press_key", key="cmd+s")
    check(wait(lambda: read(file) == "Milk\nBread\nEggs 鸡蛋\n", 10), f"the file holds {read(file)!r}")
    p("press_key", key="cmd+w")


def settings(p, mac):
    """System Settings can be looked at, not changed."""
    mac.own("System Settings")
    p("open_app", name="System Settings")
    p("click", ref=p.ref("."), refused="only the user changes anything there")


def cancelled(p, mac):
    """A call that is cancelled ends at once."""
    answer = p("wait_for", text="never there", time=60, cancel=500)
    check(answer.get("canceled") and answer["ms"] < 1500, str(answer)[:300])


CHECKS = [programs, form, passwords, notes, table, menus, points, calculator, editor, settings, cancelled]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--probe", required=True, help="ComputerProbe.dll")
    parser.add_argument("--out", required=True)
    parser.add_argument("--only", help="run the checks whose name matches this expression")
    options = parser.parse_args()
    options.probe, out = os.path.abspath(options.probe), os.path.abspath(options.out)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    mac, results, calls, stopped = Mac(out), [], [], False
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))
    try:
        mac.start()
        probe = MacProbe(options.probe, mac, calls)
        for run in CHECKS:
            what = " ".join(run.__doc__.split())
            if options.only and not re.search(options.only, what + " " + run.__name__, re.I):
                continue
            begin, detail = time.time(), ""
            try:
                run(probe, mac)
                verdict = "PASS"
            except Skip as skip:
                verdict, detail = "SKIP", str(skip)
            except SomebodyIsThere:
                print("Somebody is using the Mac: stopped.")
                stopped = True
                break
            except AssertionError as failure:
                verdict, detail = "FAIL", str(failure)
            results.append({"check": what, "verdict": verdict, "seconds": round(time.time() - begin, 1), "detail": detail})
            print(f"{verdict} {results[-1]['seconds']:6.1f} s  {what}" + (f"\n     {detail}" if detail else ""), flush=True)
        probe.close()
    finally:
        mac.stop()
    report = {"results": results, **summary(calls), "calls": calls}
    with open(os.path.join(out, "result.json"), "w", encoding="utf-8") as file:
        json.dump(report, file, indent=1, ensure_ascii=False)
    for tool, times in report["ms"].items():
        print(f"{tool:16} {times['calls']:4} calls, median {times['median']} ms, at most {times['max']} ms")
    verdicts = [result["verdict"] for result in results]
    print(", ".join(f"{verdicts.count(verdict)} {verdict}" for verdict in ("PASS", "FAIL", "SKIP")))
    return 3 if stopped else 1 if "FAIL" in verdicts else 0


if __name__ == "__main__":
    sys.exit(main())
