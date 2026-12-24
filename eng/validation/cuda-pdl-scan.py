#!/usr/bin/env python3
# Copyright (c) Zhongkai Fu. All rights reserved.
# Licensed under the BSD-3-Clause license in the repository root.
"""cuda-pdl-scan.py LIBRARY [--arch sm_120a] [--cuobjdump PATH] [--sass FILE] [--filter REGEX] [--allow REGEX] [--json OUT]

Checks every CUDA kernel of a library that takes part in programmatic dependent launch (PDL) for memory accesses that can run
before its dependency wait.

With PDL (ggml-cuda, compute capability 9.0 and later) a kernel starts while the kernel before it on the stream still runs, and
waits in cudaGridDependencySynchronize() for its results. The instruction order in the machine code decides, not the source: a load
through a __restrict__ pointer may be moved above the wait and then reads memory the previous kernel has not written yet
(ggml-org/llama.cpp#24030, #33384). This tool reads the machine code (cuobjdump -sass): the wait is ACQBULK, and for every kernel
that has one it follows the control flow from the entry and reports each global load, store or atomic that is reachable without
passing a wait. A kernel that reads weights ahead of its wait on purpose is reported too: read its source, then name it with
--allow. ggml v1.3.0 has one, mul_mat_q_few: it loads its first weight tiles (LDGSTS), which no kernel writes, before the wait, and
waits first where the matrix is computed. Both branches test the same argument, which this check does not follow, so its later loads
are reported as well.

Exit status: 0 no such access (or only in kernels that --allow names), 1 at least one, 2 the library could not be read or holds
no kernel with a wait (nothing was checked).
"""
import argparse
import json
import re
import subprocess
import sys

FUNCTION = re.compile(r"^\s*Function : (\S+)")
SECTION = re.compile(r"^\s*\.section\s+\.text\.(\S+?),")
LABEL = re.compile(r"^\s*(\.L_x_\d+|\.L_\S+):")
INSTRUCTION = re.compile(r"^\s*/\*([0-9a-f]{4,})\*/\s+(.*?);")
TARGET = re.compile(r"`\((\.L\S+?)\)")
HEX_TARGET = re.compile(r"\b0x([0-9a-f]+)\s*$")
MEMORY = re.compile(r"^(LDG|LDGSTS|STG|LD|ST|ATOMG|ATOM|RED|SULD|SUST|TEX|TLD|TLD4|TXD)(\.|\s|$)")


def split_predicate(text):
    """(predicated, opcode and operands): @P0 / @!UP3 guards, @PT none."""
    m = re.match(r"^@(!?)(U?P(?:T|\d+))\s+(.*)$", text)
    if m is None:
        return False, text
    return m.group(2) not in ("PT", "UPT") or m.group(1) == "!", m.group(3)


def check(name, lines):
    """The memory accesses of one kernel that are reachable from its entry without a dependency wait; None without a wait."""
    instructions, labels, pending = [], {}, []
    for line in lines:
        m = LABEL.match(line)
        if m is not None:
            pending.append(m.group(1))
            continue
        m = INSTRUCTION.match(line)
        if m is None:
            continue
        for label in pending:
            labels[label] = len(instructions)
        pending = []
        instructions.append((int(m.group(1), 16), m.group(2).strip()))
    if not any(split_predicate(text)[1].startswith("ACQBULK") for _, text in instructions):
        return None
    at = {address: i for i, (address, _) in enumerate(instructions)}
    found, seen, stack = [], set(), [0]
    while stack:
        i = stack.pop()
        if i in seen or i >= len(instructions):
            continue
        seen.add(i)
        address, text = instructions[i]
        predicated, op = split_predicate(text)
        code = op.split(None, 1)[0] if op else ""
        if code.startswith("ACQBULK"):
            if predicated:   # some threads may pass it
                stack.append(i + 1)
            continue
        if MEMORY.match(op):
            found.append((address, text))
        if code.startswith(("BRA", "JMP", "BRX", "JMX", "CALL", "BSSY")):
            if code.startswith("BSSY"):   # names a later reconvergence point, no jump
                stack.append(i + 1)
                continue
            targets = [labels[t] for t in TARGET.findall(op) if t in labels]
            if not targets:
                m = HEX_TARGET.search(op)
                if m is not None and int(m.group(1), 16) in at:
                    targets = [at[int(m.group(1), 16)]]
            if code.startswith(("BRX", "JMX")) and not targets:
                targets = list(labels.values())   # an indirect jump: any label of the kernel
            stack.extend(targets)
            if predicated or code.startswith("CALL") or not targets:
                stack.append(i + 1)
        elif code.startswith("EXIT"):
            if predicated:
                stack.append(i + 1)
        elif code.startswith("RET"):
            continue
        else:
            stack.append(i + 1)
    return sorted(found)


def kernels(stream):
    """(mangled name, lines) of each kernel in cuobjdump -sass output."""
    name, lines = None, []
    for line in stream:
        m = FUNCTION.match(line)
        if m is not None:
            if name is not None:
                yield name, lines
            name, lines = m.group(1), []
        elif name is not None:
            lines.append(line)
    if name is not None:
        yield name, lines


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("library", nargs="?")
    p.add_argument("--arch", default="", help="only this architecture's machine code (default: every one in the library)")
    p.add_argument("--cuobjdump", default="cuobjdump")
    p.add_argument("--sass", help="read this cuobjdump -sass output instead of a library")
    p.add_argument("--filter", default="", help="only kernels whose mangled name matches")
    p.add_argument("--allow", default="", help="kernels whose accesses are reported but do not fail the check")
    p.add_argument("--json", help="write every checked kernel's result")
    a = p.parse_args()
    if a.sass is None and a.library is None:
        p.error("give a library or --sass")
    process = None
    if a.sass is not None:
        stream = open(a.sass, errors="replace")
    else:
        process = subprocess.Popen([a.cuobjdump, "-sass"] + (["-arch", a.arch] if a.arch else []) + [a.library],
                                   stdout=subprocess.PIPE, text=True, errors="replace")
        stream = process.stdout
    total = checked = 0
    bad, rows = {}, []
    for name, lines in kernels(stream):
        total += 1
        if a.filter and not re.search(a.filter, name):
            continue
        found = check(name, lines)
        if found is None:
            rows.append(dict(kernel=name, wait=False, memory=sum(1 for x in map(INSTRUCTION.match, lines)
                                                                 if x and MEMORY.match(split_predicate(x.group(2).strip())[1]))))
            continue
        checked += 1
        rows.append(dict(kernel=name, wait=True, early=[f"/*{x:04x}*/ {t}" for x, t in found]))
        if found:
            bad[name] = found
    status = process.wait() if process is not None else 0
    print(f"{total} kernels, {checked} with a dependency wait, {len(bad)} with a memory access that can run before it")
    fail = 0
    for name, found in sorted(bad.items()):
        allowed = bool(a.allow) and re.search(a.allow, name) is not None
        fail += not allowed
        print(f"{'allowed ' if allowed else ''}{name}: {len(found)} early access(es), first: /*{found[0][0]:04x}*/ {found[0][1]}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)
    if status != 0 or checked == 0:
        print("nothing was checked", file=sys.stderr)
        return 2
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
