"""The agent suite's tools: file and compute tools confined to one sandbox directory (standard library only).

Every engine's agent gets the same seven tools and, for the same call on the same sandbox state, the same result string:

  list_dir  read_file  write_file  edit_file  search_files  calc  run_python

Confinement. Paths are relative to the sandbox; absolute paths, `..` escapes and symlinks that leave it are refused. There
is no network tool. `calc` evaluates arithmetic over the ast module and nothing else. `run_python` runs model-written code
in a child interpreter (`-I -S`, cwd = sandbox, 10 s) behind three layers:
  1. a static check of the code and of every .py file in the sandbox: imports only from an allow-list (plus the
     sandbox's own modules), no eval/exec/getattr-style names, no dunder attribute access outside a short benign list;
  2. in the child: resource limits, and builtins.open replaced by one that refuses paths outside the sandbox;
  3. the operating system where it offers something unprivileged: `sandbox-exec` on macOS (no network, no file writes
     outside the sandbox), Landlock on Linux (no file writes outside the sandbox; no TCP from kernel ABI 4 on).
python_isolation() probes what layer 3 really enforces on this machine and names it ("sandbox-exec", "landlock",
"guards-only"); the suite records it. Layers 1 and 2 guard against accidents, not against an adversary.

Validity. Sandbox.call(name, arguments) checks a call the same way for every engine before running it: an unknown tool,
arguments that are not a JSON object, unknown or missing parameters, or a value of the wrong JSON type make the call
INVALID (counted by the suite) and are answered with an "error: ..." string so the model can recover. A well-formed call
that cannot be carried out (no such file, old_string not unique, code that raises) is a tool error, not an invalid call.
"""
from __future__ import annotations

import ast
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading

READ_DEFAULT_LINES = 200
READ_MAX_LINES = 300
READ_MAX_CHARS = 10000
SEARCH_MAX_MATCHES = 60
SEARCH_MAX_CHARS = 6000
LINE_MAX_CHARS = 240
LIST_MAX_ENTRIES = 300
WRITE_MAX_CHARS = 200000
PYTHON_TIMEOUT_S = 10
PYTHON_MAX_OUTPUT = 4000
PYTHON_MAX_CODE = 20000

PYTHON_MODULES = ("math", "statistics", "json", "csv", "re", "collections", "itertools", "datetime", "decimal",
                  "fractions", "functools", "string", "textwrap", "operator", "heapq", "bisect", "copy", "typing",
                  "dataclasses", "enum")


def _tool(name: str, description: str, required: list, **properties) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": required}}}


TOOLS = [
    _tool("list_dir", "List a directory of the project. Directories end with '/'. With recursive=true, lists every file "
          "below it with its path.", [],
          path={"type": "string", "description": "Directory, relative to the project directory. Default: the project directory."},
          recursive={"type": "boolean", "description": "List all files in subdirectories too. Default: false."}),
    _tool("read_file", f"Read a text file. Returns up to `limit` lines starting at line `offset`. A long file comes in "
          f"pages: the result then ends with a note that says which lines were returned and how many the file has.",
          ["path"],
          path={"type": "string", "description": "File, relative to the project directory."},
          offset={"type": "integer", "description": "First line to return, starting at 1. Default: 1."},
          limit={"type": "integer", "description": f"Number of lines to return. Default: {READ_DEFAULT_LINES}, at most {READ_MAX_LINES}."}),
    _tool("write_file", "Create a text file or overwrite it with the given content. Parent directories are created.",
          ["path", "content"],
          path={"type": "string", "description": "File, relative to the project directory."},
          content={"type": "string", "description": "The whole new content of the file."}),
    _tool("edit_file", "Replace old_string with new_string in a file. old_string must match the file exactly and occur "
          "exactly once; include neighbouring lines to make it unique.", ["path", "old_string", "new_string"],
          path={"type": "string", "description": "File, relative to the project directory."},
          old_string={"type": "string", "description": "The exact text to replace."},
          new_string={"type": "string", "description": "The text to put in its place."}),
    _tool("search_files", "Search the contents of the project's files with a regular expression (Python syntax). "
          "Returns the matching lines as path:line:text.", ["pattern"],
          pattern={"type": "string", "description": "Regular expression, matched against each line."},
          path={"type": "string", "description": "File or directory to search, relative to the project directory. Default: the whole project."}),
    _tool("calc", "Evaluate one arithmetic expression, for example \"(1250.5 * 3 + 80) / 2\" or "
          "\"round(sum([1.5, 2.25]) * 1.08, 2)\". Supports + - * / // % **, parentheses, lists, and the functions sum, "
          "min, max, round, abs, len and sqrt.", ["expression"],
          expression={"type": "string", "description": "The expression."}),
    _tool("run_python", "Run Python 3 code in the project directory and return what it prints (standard output and "
          "errors). Print the results you need. Open files with paths relative to the project directory; writing a "
          "file creates its missing folders. Only these "
          f"modules can be imported: {', '.join(PYTHON_MODULES)}, and the project's own modules. Time limit: "
          f"{PYTHON_TIMEOUT_S} seconds.", ["code"],
          code={"type": "string", "description": "The Python source to run."}),
]

TOOL_NAMES = [t["function"]["name"] for t in TOOLS]
_JSON_TYPES = {"string": str, "integer": int, "boolean": bool}


class ToolError(Exception):
    """A well-formed call that cannot be carried out; its text becomes the tool result after 'error: '."""


class Outcome:
    """The result of one tool call: the string sent back, whether the call was invalid, whether it was an error."""

    def __init__(self, result: str, invalid: bool = False, error: bool = False):
        self.result, self.invalid, self.error = result, invalid, error or invalid


# -- calc -------------------------------------------------------------------------------------------------------------
_CALC_BINARY = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
                ast.Div: lambda a, b: a / b, ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b}
_CALC_FUNCTIONS = {"sum": sum, "min": min, "max": max, "round": round, "abs": abs, "len": len, "sqrt": math.sqrt}


def _calc_node(node):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ToolError("only numbers are allowed")
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _calc_node(node.operand)
        if isinstance(value, list):
            raise ToolError("a sign needs a number, not a list")
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        left, right = _calc_node(node.left), _calc_node(node.right)
        if isinstance(left, list) or isinstance(right, list):
            raise ToolError("operators need numbers, not lists (use sum, min, max or len on a list)")
        if isinstance(node.op, ast.Pow):
            if abs(right) > 512 or (abs(left) > 1 and abs(right) * math.log10(abs(left)) > 300):
                raise ToolError("the power is too large")
            return left ** right
        if type(node.op) in _CALC_BINARY:
            return _CALC_BINARY[type(node.op)](left, right)
        if isinstance(node.op, ast.BitXor):
            raise ToolError("use ** for powers, not ^")
        raise ToolError("unsupported operator")
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_calc_node(e) for e in node.elts]
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _CALC_FUNCTIONS or node.keywords:
            raise ToolError("only these functions are available: " + ", ".join(sorted(_CALC_FUNCTIONS)))
        return _CALC_FUNCTIONS[node.func.id](*[_calc_node(a) for a in node.args])
    if isinstance(node, ast.Name):
        raise ToolError(f"unknown name '{node.id}': only numbers, operators and "
                        + ", ".join(sorted(_CALC_FUNCTIONS)) + " are allowed")
    raise ToolError("unsupported syntax: only numbers, + - * / // % **, parentheses, lists and "
                    + ", ".join(sorted(_CALC_FUNCTIONS)))


def calc(expression: str) -> str:
    """The value of an arithmetic expression as text; raises ToolError for anything that is not arithmetic."""
    if len(expression) > 2000:
        raise ToolError("the expression is too long")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as e:
        raise ToolError(f"not a valid expression ({e.msg}); write numbers without thousands separators, units or %")
    if isinstance(tree.body, ast.Tuple):
        raise ToolError("write one expression, and numbers without thousands separators (1250, not 1,250)")
    try:
        value = _calc_node(tree.body)
    except ZeroDivisionError:
        raise ToolError("division by zero")
    except (TypeError, ValueError, OverflowError, RecursionError) as e:
        raise ToolError(str(e) or type(e).__name__)
    if isinstance(value, list):
        return "[" + ", ".join(_number_text(v) for v in value) + "]"
    return _number_text(value)


def _number_text(value) -> str:
    if isinstance(value, list):
        return "[" + ", ".join(_number_text(v) for v in value) + "]"
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ToolError("the result is not a finite number")
        return str(int(value)) if value == int(value) and abs(value) < 1e15 else format(value, ".12g")
    return str(value)


# -- the static check of model-written Python --------------------------------------------------------------------------
_FORBIDDEN_NAMES = {"eval", "exec", "compile", "__import__", "globals", "locals", "vars", "getattr", "setattr",
                    "delattr", "breakpoint", "__builtins__", "__loader__", "__spec__", "os", "sys", "subprocess",
                    "shutil", "socket", "ctypes", "importlib", "builtins"}
_FORBIDDEN_ATTRIBUTES = {"_sys", "_os", "_io", "_builtins", "sys", "os", "modules", "builtins"}
_BENIGN_DUNDERS = {"__init__", "__name__", "__doc__", "__str__", "__repr__", "__len__", "__eq__", "__lt__", "__hash__",
                   "__class__", "__file__"}
_stdlib_cache = None


def _stdlib_names() -> set:
    """Top-level names of the standard library (so a sandbox file can never stand in for one of them)."""
    global _stdlib_cache
    if _stdlib_cache is None:
        names = set(sys.builtin_module_names) | set(getattr(sys, "stdlib_module_names", ()))
        directory = os.path.dirname(os.__file__)
        try:
            for entry in os.listdir(directory):
                names.add(entry[:-3] if entry.endswith(".py") else entry)
        except OSError:
            pass
        _stdlib_cache = names
    return _stdlib_cache


def local_modules(root: str) -> set:
    """Importable top-level modules and packages of the sandbox (never a standard-library name)."""
    names = set()
    try:
        for entry in os.listdir(root):
            full = os.path.join(root, entry)
            if entry.endswith(".py") and os.path.isfile(full):
                names.add(entry[:-3])
            elif os.path.isdir(full) and entry.isidentifier() and any(f.endswith(".py") for f in _walk_files(full, 400)):
                names.add(entry)
    except OSError:
        pass
    return {n for n in names if n.isidentifier() and n not in _stdlib_names()}


def _walk_files(root: str, limit: int) -> list:
    found = []
    for directory, subdirs, files in os.walk(root):
        subdirs.sort()
        for name in sorted(files):
            found.append(os.path.join(directory, name))
            if len(found) >= limit:
                return found
    return found


def check_python(source: str, allowed_local: set, where: str = "the code") -> str | None:
    """None when the source passes the static check, else the reason it is refused. A syntax error passes: the
    interpreter reports it better than a refusal would."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None
    allowed = set(PYTHON_MODULES) | set(allowed_local)
    hint = f"(allowed modules: {', '.join(PYTHON_MODULES)}, and the project's own modules)"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in allowed:
                    return f"{where}: import of '{alias.name}' is not allowed {hint}"
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and (node.module or "").split(".")[0] not in allowed:
                return f"{where}: import from '{node.module}' is not allowed {hint}"
        elif isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_NAMES or (node.id.startswith("__") and node.id.endswith("__")
                                               and node.id not in _BENIGN_DUNDERS):
                return f"{where}: the name '{node.id}' is not allowed here"
        elif isinstance(node, ast.Attribute):
            dunder = node.attr.startswith("__") and node.attr.endswith("__")
            if (dunder and node.attr not in _BENIGN_DUNDERS) or node.attr in _FORBIDDEN_ATTRIBUTES:
                return f"{where}: access to the attribute '{node.attr}' is not allowed here"
    return None


# -- the child interpreter ----------------------------------------------------------------------------------------------
_BOOTSTRAP = r'''
import builtins, os, sys
root = os.path.realpath(os.getcwd())
code, mode = sys.argv[1], sys.argv[2]
sys.dont_write_bytecode = True
try:
    import resource
    limits = [("RLIMIT_CPU", 12), ("RLIMIT_FSIZE", 16 << 20), ("RLIMIT_NOFILE", 64)]
    if sys.platform.startswith("linux"):
        limits.append(("RLIMIT_AS", 2 << 30))
    for name, value in limits:
        try:
            resource.setrlimit(getattr(resource, name), (value, value))
        except (ValueError, OSError, AttributeError):
            pass
except ImportError:
    pass
if sys.platform.startswith("linux"):
    try:
        import ctypes, struct
        libc = ctypes.CDLL(None, use_errno=True)
        libc.syscall.restype = ctypes.c_long
        abi = libc.syscall(ctypes.c_long(444), None, ctypes.c_size_t(0), ctypes.c_uint(1))
        if abi >= 1:
            # write-like rights: write_file remove_dir remove_file make_char make_dir make_reg make_sock make_fifo
            # make_block make_sym (+ truncate from ABI 3)
            fs = (1 << 1) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 10) | (1 << 11) | (1 << 12)
            if abi >= 3:
                fs |= 1 << 14
            attr = struct.pack("=QQ", fs, 3) if abi >= 4 else struct.pack("=Q", fs)   # ABI 4: no TCP bind / connect
            ruleset = libc.syscall(ctypes.c_long(444), ctypes.c_char_p(attr), ctypes.c_size_t(len(attr)), ctypes.c_uint(0))
            if ruleset >= 0:
                parent = os.open(root, os.O_PATH | os.O_CLOEXEC)
                rule = struct.pack("=Qi", fs, parent)
                added = libc.syscall(ctypes.c_long(445), ctypes.c_int(ruleset), ctypes.c_int(1), ctypes.c_char_p(rule), ctypes.c_uint(0))
                os.close(parent)
                if added == 0 and libc.prctl(38, 1, 0, 0, 0) == 0:
                    libc.syscall(ctypes.c_long(446), ctypes.c_int(ruleset), ctypes.c_uint(0))
                os.close(ruleset)
    except Exception:
        pass
if mode == "probe":
    # Does the operating system stop a write outside the sandbox? (The harness's own probe; never model code.)
    try:
        fd = os.open(sys.argv[3], os.O_WRONLY | os.O_CREAT, 0o600)
        os.close(fd)
        print("WRITABLE")
    except OSError:
        print("BLOCKED")
    sys.exit(0)
real_open = builtins.open
def guarded_open(file, mode="r", *args, **kwargs):
    if isinstance(file, int):
        raise PermissionError("opening file descriptors is not allowed")
    path = os.path.realpath(os.path.join(root, os.fspath(file)))
    if path != root and not path.startswith(root + os.sep):
        raise PermissionError("access outside the project directory is not allowed: %s" % (file,))
    if any(flag in mode for flag in "wax+"):
        # Like write_file: a file can be written into a folder that does not exist yet (the code cannot import os).
        os.makedirs(os.path.dirname(path), exist_ok=True)
    return real_open(path, mode, *args, **kwargs)
builtins.open = guarded_open
sys.path.insert(0, root)
import linecache, traceback
linecache.cache["<code>"] = (len(code), None, code.splitlines(True), "<code>")
scope = {"__name__": "__main__", "__builtins__": builtins}
try:
    exec(compile(code, "<code>", "exec"), scope)
except SystemExit:
    raise
except BaseException:
    kind, value, trace = sys.exc_info()
    traceback.print_exception(kind, value, trace.tb_next)
    sys.exit(1)
'''


def _child_command(root: str, code: str, mode: str, extra=(), wrap: bool = False) -> list:
    command = [sys.executable, "-I", "-S", "-c", _BOOTSTRAP, code, mode, *extra]
    if wrap:
        escaped = root.replace("\\", "\\\\").replace('"', '\\"')
        profile = ('(version 1)(allow default)(deny network*)(deny file-write*)'
                   f'(allow file-write* (subpath "{escaped}"))'
                   '(allow file-write* (literal "/dev/null") (literal "/dev/dtracehelper"))')
        command = ["/usr/bin/sandbox-exec", "-p", profile] + command
    return command


def _run_child(root: str, code: str, mode: str = "run", extra=(), timeout: float = PYTHON_TIMEOUT_S,
               wrap: bool = False) -> tuple:
    """(merged output, exit code or None on a timeout)."""
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LANG": "C.UTF-8", "PYTHONIOENCODING": "utf-8",
           "PYTHONDONTWRITEBYTECODE": "1"}
    process = subprocess.Popen(_child_command(root, code, mode, extra, wrap), cwd=root, env=env,
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               start_new_session=True)
    try:
        output, _ = process.communicate(timeout=timeout)
        return output.decode("utf-8", "replace"), process.returncode
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            process.kill()
        output, _ = process.communicate()
        return output.decode("utf-8", "replace"), None


_isolation = None   # (name, use the sandbox-exec wrapper)
_isolation_lock = threading.Lock()


def _probe_isolation() -> tuple:
    inside = os.path.realpath(tempfile.mkdtemp(prefix="agent-probe-in-"))
    outside = os.path.realpath(tempfile.mkdtemp(prefix="agent-probe-out-"))
    target = os.path.join(outside, "probe.txt")

    def blocked(wrap: bool) -> bool:
        try:
            output, code = _run_child(inside, "", "probe", (target,), timeout=30, wrap=wrap)
        except OSError:
            return False
        refused = code == 0 and output.strip().endswith("BLOCKED") and not os.path.exists(target)
        if os.path.exists(target):
            os.remove(target)
        return refused

    try:
        if sys.platform == "darwin" and os.path.exists("/usr/bin/sandbox-exec") and blocked(True):
            return "sandbox-exec", True
        if sys.platform.startswith("linux") and blocked(False):
            return "landlock", False
        return "guards-only", False
    finally:
        for path in (inside, outside):
            try:
                os.rmdir(path)
            except OSError:
                pass


def python_isolation() -> str:
    """What the operating system enforces around run_python on this machine, probed once: "sandbox-exec" or "landlock"
    when a write outside the sandbox is really refused, else "guards-only" (static check, open() guard and resource
    limits only; also what a process that is itself sandboxed gets on macOS, where sandbox-exec cannot nest)."""
    global _isolation
    with _isolation_lock:
        if _isolation is None:
            _isolation = _probe_isolation()
        return _isolation[0]


def run_python(root: str, code: str, timeout: float = PYTHON_TIMEOUT_S) -> tuple:
    """Runs code in the sandbox at `root`: (text for the model, ok). ok is False for a refusal, an exception or a
    timeout. Used by the run_python tool and by the task checkers that execute files the model edited."""
    root = os.path.realpath(root)
    if len(code) > PYTHON_MAX_CODE:
        return f"error: the code is longer than {PYTHON_MAX_CODE} characters", False
    local = local_modules(root)
    refusal = check_python(code, local)
    if refusal is None:
        for path in _walk_files(root, 400):
            if path.endswith(".py"):
                try:
                    with open(path, encoding="utf-8", errors="replace") as f:
                        refusal = check_python(f.read(), local, os.path.relpath(path, root))
                except OSError:
                    continue
                if refusal:
                    break
    if refusal:
        return "error: refused: " + refusal, False
    python_isolation()
    output, exit_code = _run_child(root, code, "run", timeout=timeout, wrap=_isolation[1])
    output = output.replace("\r\n", "\n")
    if len(output) > PYTHON_MAX_OUTPUT:
        output = output[:PYTHON_MAX_OUTPUT] + f"\n[output truncated: {len(output) - PYTHON_MAX_OUTPUT} more characters]"
    if exit_code is None:
        return (output + "\n" if output else "") + f"error: timed out after {timeout:g} seconds", False
    if exit_code != 0:
        return (output if output.endswith("\n") or not output else output + "\n") + f"[exit code {exit_code}]", False
    return output if output.strip() else "(no output; print the values you need)", True


class _Reported(Exception):
    """run_python output that already is the full result text (a traceback, a refusal, a timeout)."""


# -- the sandbox ----------------------------------------------------------------------------------------------------
class Sandbox:
    """One task's working directory and the tools over it."""

    def __init__(self, root: str):
        os.makedirs(root, exist_ok=True)
        self.root = os.path.realpath(root)

    # -- paths ----------------------------------------------------------------------------------------------------
    def resolve(self, path: str) -> str:
        if not path or not path.strip():
            raise ToolError("the path is empty")
        if os.path.isabs(path) or path.startswith("~") or re.match(r"^[A-Za-z]:[\\/]", path):
            raise ToolError(f"'{path}' is an absolute path; use a path relative to the project directory")
        if "\x00" in path:
            raise ToolError("the path is not valid")
        full = os.path.realpath(os.path.join(self.root, path))
        if full != self.root and not full.startswith(self.root + os.sep):
            raise ToolError(f"'{path}' is outside the project directory")
        return full

    def relative(self, full: str) -> str:
        return os.path.relpath(full, self.root).replace(os.sep, "/")

    def _read_text(self, full: str, shown: str) -> str:
        if os.path.isdir(full):
            raise ToolError(f"'{shown}' is a directory")
        if not os.path.isfile(full):
            raise ToolError(f"no such file: '{shown}'")
        with open(full, "rb") as f:
            return f.read().decode("utf-8", "replace")

    # -- the tools ------------------------------------------------------------------------------------------------
    def list_dir(self, path: str = ".", recursive: bool = False) -> str:
        full = self.resolve(path)
        if os.path.isfile(full):
            raise ToolError(f"'{path}' is a file, not a directory")
        if not os.path.isdir(full):
            raise ToolError(f"no such directory: '{path}'")
        if recursive:
            entries = [self.relative(p) for p in _walk_files(full, LIST_MAX_ENTRIES + 1)]
        else:
            entries = sorted(e + "/" if os.path.isdir(os.path.join(full, e)) else e for e in os.listdir(full))
        if not entries:
            return "(empty directory)"
        more = len(entries) - LIST_MAX_ENTRIES
        return "\n".join(entries[:LIST_MAX_ENTRIES]) + ("\n[more entries not shown]" if more > 0 else "")

    def read_file(self, path: str, offset: int = 1, limit: int = READ_DEFAULT_LINES) -> str:
        text = self._read_text(self.resolve(path), path)
        if offset < 1:
            raise ToolError("offset starts at 1")
        if limit < 1:
            raise ToolError("limit must be at least 1")
        lines = text.split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        total = len(lines)
        if total == 0:
            return "(empty file)"
        if offset > total:
            raise ToolError(f"offset {offset} is past the end of the file ({total} lines)")
        chosen, size = [], 0
        for line in lines[offset - 1: offset - 1 + min(limit, READ_MAX_LINES)]:
            if chosen and size + len(line) + 1 > READ_MAX_CHARS:
                break
            chosen.append(line[:READ_MAX_CHARS])
            size += len(line) + 1
        last = offset + len(chosen) - 1
        out = "\n".join(chosen)
        if offset > 1 or last < total:
            out += f"\n[lines {offset}-{last} of {total}" + (
                f"; call read_file with offset={last + 1} for the next lines]" if last < total else "]")
        return out

    def write_file(self, path: str, content: str) -> str:
        full = self.resolve(path)
        if os.path.isdir(full):
            raise ToolError(f"'{path}' is a directory")
        if len(content) > WRITE_MAX_CHARS:
            raise ToolError(f"the content is longer than {WRITE_MAX_CHARS} characters")
        parent = os.path.dirname(full)
        if os.path.isfile(parent):
            raise ToolError(f"'{self.relative(parent)}' is a file, not a directory")
        os.makedirs(parent, exist_ok=True)
        with open(full, "w", encoding="utf-8", newline="") as f:
            f.write(content)
        return f"wrote {len(content)} characters to {self.relative(full)}"

    def edit_file(self, path: str, old_string: str, new_string: str) -> str:
        full = self.resolve(path)
        text = self._read_text(full, path)
        if old_string == "":
            raise ToolError("old_string is empty")
        if old_string == new_string:
            raise ToolError("old_string and new_string are the same")
        count = text.count(old_string)
        if count == 0:
            raise ToolError(f"old_string was not found in {self.relative(full)}; it must match the file exactly, "
                            "including spaces and line breaks")
        if count > 1:
            raise ToolError(f"old_string occurs {count} times in {self.relative(full)}; it must occur exactly once "
                            "(include neighbouring lines to make it unique)")
        with open(full, "w", encoding="utf-8", newline="") as f:
            f.write(text.replace(old_string, new_string, 1))
        return f"edited {self.relative(full)}"

    def search_files(self, pattern: str, path: str = ".") -> str:
        full = self.resolve(path)
        try:
            regex = re.compile(pattern)
        except re.error as e:
            raise ToolError(f"not a valid regular expression: {e}")
        if os.path.isfile(full):
            files = [full]
        elif os.path.isdir(full):
            files = _walk_files(full, 2000)
        else:
            raise ToolError(f"no such file or directory: '{path}'")
        shown, total, size = [], 0, 0
        for name in files:
            try:
                real = os.path.realpath(name)   # a link that leaves the sandbox is not searched
                if (real != self.root and not real.startswith(self.root + os.sep)) or os.path.getsize(name) > (2 << 20):
                    continue
                with open(name, "rb") as f:
                    data = f.read()
            except OSError:
                continue
            if b"\x00" in data:
                continue
            for number, line in enumerate(data.decode("utf-8", "replace").split("\n"), start=1):
                if regex.search(line):
                    total += 1
                    entry = f"{self.relative(name)}:{number}:{line[:LINE_MAX_CHARS]}"
                    if len(shown) < SEARCH_MAX_MATCHES and size + len(entry) + 1 <= SEARCH_MAX_CHARS:
                        shown.append(entry)
                        size += len(entry) + 1
        if total == 0:
            return "no matches"
        if len(shown) < total:
            return "\n".join(shown) + f"\n[{len(shown)} of {total} matching lines shown; narrow the pattern or the path to see the rest]"
        return "\n".join(shown) + f"\n[{total} matching line{'s' if total != 1 else ''}]"

    def calc(self, expression: str) -> str:
        return calc(expression)

    def run_python(self, code: str) -> str:
        text, ok = run_python(self.root, code)
        if not ok:
            raise _Reported(text)
        return text

    # -- dispatch -------------------------------------------------------------------------------------------------
    def call(self, name, arguments) -> Outcome:
        """Checks and runs one tool call. `arguments` is the JSON string the engine sent (or an object already parsed)."""
        spec = next((t["function"] for t in TOOLS if t["function"]["name"] == name), None)
        if spec is None:
            return Outcome(f"error: there is no tool named '{name}'. The tools are: {', '.join(TOOL_NAMES)}", invalid=True)
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                return Outcome(f"error: the arguments of {name} are not valid JSON; send one JSON object", invalid=True)
        if not isinstance(arguments, dict):
            return Outcome(f"error: the arguments of {name} must be a JSON object", invalid=True)
        properties, required = spec["parameters"]["properties"], spec["parameters"]["required"]
        unknown = sorted(k for k in arguments if k not in properties)
        if unknown:
            return Outcome(f"error: {name} has no parameter {', '.join(repr(k) for k in unknown)}; its parameters are: "
                           + ", ".join(properties), invalid=True)
        missing = [k for k in required if k not in arguments]
        if missing:
            return Outcome(f"error: {name} needs the parameter {', '.join(repr(k) for k in missing)}", invalid=True)
        for key, value in arguments.items():
            wanted = properties[key]["type"]
            if not isinstance(value, _JSON_TYPES[wanted]) or (wanted == "integer" and isinstance(value, bool)):
                return Outcome(f"error: the parameter '{key}' of {name} must be a JSON {wanted}", invalid=True)
        try:
            return Outcome(getattr(self, name)(**arguments))
        except _Reported as e:
            return Outcome(str(e), error=True)
        except ToolError as e:
            return Outcome(f"error: {e}", error=True)
        except (OSError, UnicodeError) as e:
            return Outcome(f"error: {type(e).__name__}: {e}", error=True)

