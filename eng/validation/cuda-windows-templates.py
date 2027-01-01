#!/usr/bin/env python3
# Copyright (c) Zhongkai Fu. All rights reserved.
# Licensed under the BSD-3-Clause license in the repository root.
"""cuda-windows-templates.py BUILD_DIR [--arch 75,120a] [--jobs N] [--sources REGEX] [--all]

Checks on Linux that nvcc makes the same code of TensorSharp's CUDA sources as on Windows.

On Windows nvcc's front end reads the body of a template only where the template is instantiated. A branch of an `if constexpr`
that is not taken then ends at the wrong place if it has no braces and its statement ends in one:

    if constexpr (PARTS == 2)
        for (...) { ... }
    const int row = row0 + mine;      // gone where PARTS is not 2

If the lost statement declares something, the Windows build fails. If not, the compiler says nothing and the kernel computes
something else. With --no_parse_templates the front end reads templates that way on Linux too, so this compiles every source to PTX
both ways and compares the two. Before that it does so with the lines above, to see that this nvcc still loses the statement: a
check that cannot fail says nothing. Only the optimizer's first level is used: above it the same kernel does not always become the
same code (some of ggml-cuda's for flash attention come out in two or three forms, by turns).

BUILD_DIR is a build of TensorSharp.GGML.Native with a compile_commands.json: configured with CMAKE_EXPORT_COMPILE_COMMANDS=ON in
the environment or on CMake's command line. Nothing has to be built in it. The code is made for the build's own GPU generations
unless --arch names others. --all takes ggml-cuda's sources as well.

Exit status: 0 the same code, 1 a source that differs or does not compile one of the two ways, 2 nothing was compared.
"""
import argparse
import concurrent.futures
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile

AS_WINDOWS = ["-Xcudafe", "--no_parse_templates"]
STEADY = ["-Xcicc", "-O1"]
SAMPLE = """
template <int PARTS> __device__ __forceinline__ void sample(int* to)
{
    if constexpr (PARTS == 2)
        for (int i = 0; i < 2; ++i) { to[i] = i; }
    to[7] = 1234567;
}
__global__ void kernel(int* to) { sample<1>(to); }
"""
COMMENT = re.compile(r"//.*")
# A label and a function's own memory are named by the function's place in the file, and the two readings can instantiate the kernels
# in another order.
PLACE = re.compile(r"(\$L__BB|__local_depot)\d+")
# The name of something that only its file can see holds the compiler's process id (and, before it, the length with that id).
INTERNAL = re.compile(r"\d*(_INTERNAL_[0-9a-f]{8}_\d+_\w+?_[0-9a-f]{8}_)\d+")
ARCHITECTURE = re.compile(r"(?:^|[=,])arch=compute_(\w+)")
FUNCTION = re.compile(r"^\s*(?:\.\w+\s+)*\.(?:entry|func)\s+(?:\(.*?\)\s*)?([\w$]+)", re.M)


def compiler_call(entry):
    """(nvcc and the options of a compile command that say what is compiled, the GPU generations it is compiled for)."""
    words = entry.get("arguments") or shlex.split(entry["command"])
    nvcc = next(i for i, word in enumerate(words) if os.path.basename(word) in ("nvcc", "nvcc.exe"))
    call, i = [words[nvcc]], nvcc + 1
    while i < len(words):
        word = words[i]
        if word in ("-o", "-MT", "-MF", "--generate-code", "-gencode", "-arch"):
            i += 2
            continue
        if word not in ("-c", "-MD") and not word.startswith(("--generate-code=", "-gencode=", "-arch=")):
            call.append(word)
        i += 1
    return call, [match.group(1) for word in words if (match := ARCHITECTURE.search(word)) is not None]


def ptx(call, directory, arch, windows, output):
    """The code of one source: (the text of each kernel and function by its name, errors)."""
    run = subprocess.run([*call, "-ptx", f"-arch=sm_{arch}", *STEADY, *(AS_WINDOWS if windows else []), "-o", output],
                         cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    if run.returncode != 0:
        errors = [line for line in run.stdout.splitlines() if "error" in line.lower()] or run.stdout.splitlines()
        return None, list(dict.fromkeys(errors))
    with open(output, encoding="utf-8") as file:
        text = INTERNAL.sub(r"\1", PLACE.sub(r"\1", COMMENT.sub("", file.read())))
    os.remove(output)
    starts = list(FUNCTION.finditer(text))
    edges = [start.start() for start in starts] + [len(text)]
    code = {"(before the first function)": sorted(text[:edges[0]].splitlines())}   # (constants: their order says nothing)
    code.update((start.group(1), text[start.start():end]) for start, end in zip(starts, edges[1:]))
    return code, []


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("build_dir")
    parser.add_argument("--arch", default="", help="compute capabilities, such as 75,120a; those of the build by default")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--sources", default="", help="only sources whose file name matches this regular expression")
    parser.add_argument("--all", action="store_true", help="ggml-cuda's sources as well")
    args = parser.parse_args()

    try:
        with open(os.path.join(args.build_dir, "compile_commands.json"), encoding="utf-8") as file:
            commands = json.load(file)
    except OSError as error:
        print(f"{error}: configure the build with CMAKE_EXPORT_COMPILE_COMMANDS=ON", file=sys.stderr)
        return 2
    sources = {}
    for entry in commands:
        path = os.path.normpath(os.path.join(entry["directory"], entry["file"]))
        own = f"{os.sep}ggml-cuda{os.sep}" not in path
        if path.endswith(".cu") and (own or args.all) and re.search(args.sources, os.path.basename(path)):
            sources.setdefault(path, entry)
    if not sources:
        print("no CUDA source in this build", file=sys.stderr)
        return 2

    nvcc, archs = compiler_call(next(iter(sources.values())))
    if args.arch:
        archs = args.arch.split(",")
    if not archs:
        print("the build names no GPU generation: pass --arch", file=sys.stderr)
        return 2
    wrong = 0
    with tempfile.TemporaryDirectory() as work:
        sample = os.path.join(work, "sample.cu")
        with open(sample, "w", encoding="utf-8") as file:
            file.write(SAMPLE)
        (plain, errors), (lost, more) = (ptx([nvcc[0], "-std=c++17", sample], work, archs[-1], windows, sample + ".ptx")
                                         for windows in (False, True))
        if plain is None or lost is None or "1234567" not in str(plain) or "1234567" in str(lost):
            print("With this nvcc --no_parse_templates does not lose the sample's statement, so nothing was checked: either the front end "
                  "was corrected, or the option no longer does what Windows does.", *errors, *more, sep="\n", file=sys.stderr)
            return 2

        def compile_one(job):
            number, (path, arch, windows) = job
            return ptx(compiler_call(sources[path])[0], sources[path]["directory"], arch, windows, os.path.join(work, f"{number}.ptx"))

        pairs = [(path, arch) for path in sorted(sources) for arch in archs]
        with concurrent.futures.ThreadPoolExecutor(max(1, args.jobs)) as pool:
            made = pool.map(compile_one, enumerate((path, arch, windows) for path, arch in pairs for windows in (False, True)))
            for path, arch in pairs:
                (linux, linux_errors), (windows, windows_errors) = next(made), next(made)
                if linux is not None and linux == windows:
                    continue
                wrong += 1
                print(f"{os.path.basename(path)}, sm_{arch}:")
                for system, errors in (("Linux", linux_errors), ("Windows", windows_errors)):
                    for line in errors[:8]:
                        print(f"  does not compile as {system} reads it: {line.strip()}")
                if linux is not None and windows is not None:
                    for name in sorted(linux.keys() | windows.keys()):
                        if linux.get(name) != windows.get(name):
                            print(f"  other code as Windows reads it: {name}")
    print(f"{len(sources)} sources for {', '.join('sm_' + arch for arch in archs)}: "
          + (f"{wrong} of {len(pairs)} are not the same code both ways" if wrong else "the same code both ways"))
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
