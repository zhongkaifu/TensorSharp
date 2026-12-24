"""Unit tests of run-full-suite-chunked.py: a chunk that runs out of time leaves no process behind (no build, no model)."""
import importlib.util
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = importlib.util.spec_from_file_location("run_full_suite_chunked", os.path.join(HERE, "run-full-suite-chunked.py"))
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)

# Stands in for `dotnet`: test -> console -> host, as `dotnet test` starts them. The host outlives its parents unless it is
# ended itself; the console writes the results when its host has gone, or hangs (mode "stuck").
DOTNET = """#!{python}
import os, subprocess, sys, time
role = os.environ.get("ROLE", "test")
with open(os.path.join({pids!r}, role), "w") as f:
    f.write(str(os.getpid()))
if role == "host":
    time.sleep(120)
else:
    subprocess.call([sys.argv[0]], env=dict(os.environ, ROLE="console" if role == "test" else "host"))
    if role == "console":
        if {mode!r} == "stuck":
            time.sleep(120)
        print("The active test run was aborted.", flush=True)
"""


def alive(pid):
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(state) and not state.startswith("Z")


@unittest.skipIf(os.name == "nt", "the stand-in is a POSIX script")
class TimeoutTests(unittest.TestCase):
    def run_until_timeout(self, mode, grace=None):
        with tempfile.TemporaryDirectory() as d:
            tool, pids = os.path.join(d, "dotnet"), os.path.join(d, "pids")
            os.mkdir(pids)
            with open(tool, "w") as f:
                f.write(DOTNET.format(python=sys.executable, pids=pids, mode=mode))
            os.chmod(tool, 0o755)
            path, stop = os.environ["PATH"], runner.stop_run
            os.environ["PATH"] = d + os.pathsep + path
            if grace is not None:
                runner.stop_run = lambda process: stop(process, grace)
            try:
                started = time.time()
                result = runner.run_chunk(d, d, 0, "FullyQualifiedName~X.", 5)
                seconds = time.time() - started
            finally:
                os.environ["PATH"], runner.stop_run = path, stop
            running = {f.name: int(f.read_text()) for f in pathlib.Path(pids).iterdir()}
            self.assertEqual(sorted(running), ["console", "host", "test"])
            self.assertEqual([role for role, pid in running.items() if alive(pid)], [])
            with open(os.path.join(d, result["log"])) as f:
                return result, f.read(), seconds

    def test_the_test_host_ends_with_its_chunk_and_the_console_still_reports(self):
        result, log, seconds = self.run_until_timeout("reports")
        self.assertEqual(result["rc"], "timeout")
        self.assertIn("aborted", log)
        self.assertLess(seconds, 30)

    def test_a_console_that_hangs_is_ended_after_the_grace_time(self):
        result, log, seconds = self.run_until_timeout("stuck", grace=1)
        self.assertEqual((result["rc"], log), ("timeout", ""))
        self.assertLess(seconds, 30)


if __name__ == "__main__":
    unittest.main()
