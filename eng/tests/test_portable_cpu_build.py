"""Distributed native libraries must be compiled for a baseline CPU, not the build machine's.

Issue #491: the release workflow built ggml-cpu for its AVX-512 runners, so the Windows packages
died with an illegal instruction on every CPU without AVX-512. These checks cover how the choice
reaches CMake; CMakeLists.txt itself fails the configure when the baseline did not take effect.
"""

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[2]
NATIVE = REPO / "TensorSharp.GGML.Native"
VARIABLE = "TENSORSHARP_GGML_NATIVE_PORTABLE_CPU"


class DistributedBuildTests(unittest.TestCase):
    def test_every_release_job_that_builds_apps_selects_the_baseline(self):
        workflow = (REPO / ".github/workflows/release-binaries.yml").read_text(encoding="utf-8")
        build = re.search(r"^  build:\n(.*?)^    steps:\n", workflow, re.MULTILINE | re.DOTALL)
        self.assertIsNotNone(build, "the release workflow has no `build` job")
        self.assertRegex(build.group(1), rf'(?m)^      {VARIABLE}: "ON"$')
        # GB10 is built by its own Dockerfile, which turns the build machine's CPU off directly.
        self.assertIn("-DGGML_NATIVE=OFF", (REPO / "eng/Dockerfile.gb10").read_text(encoding="utf-8"))

    def test_every_desktop_build_script_forwards_the_choice(self):
        for script in ("build-windows.ps1", "build-linux.sh", "build-macos.sh"):
            with self.subTest(script=script):
                self.assertIn(f"-D{VARIABLE}=", (NATIVE / script).read_text(encoding="utf-8"))

    def test_changing_the_choice_reruns_the_native_build(self):
        project = (REPO / "TensorSharp.Backends.GGML/TensorSharp.Backends.GGML.csproj").read_text(encoding="utf-8")
        key = re.search(r"<_GgmlNativeConfigKey>(.*)</_GgmlNativeConfigKey>", project)
        self.assertIn(f"$({VARIABLE})", key.group(1))


@unittest.skipUnless(sys.platform.startswith("linux"), "build-linux.sh is a Linux build script")
class BuildLinuxPortableCpuTests(unittest.TestCase):
    def configure(self, *arguments, value=None):
        """The CMake configure line the real build-linux.sh runs, with a fake cmake and fetch-ggml."""
        with tempfile.TemporaryDirectory(prefix="tsg-portable-cpu-") as temporary:
            root = Path(temporary)
            native, eng, tools = root / "TensorSharp.GGML.Native", root / "eng", root / "tools"
            for directory in (native, eng, tools):
                directory.mkdir()
            shutil.copy2(NATIVE / "build-linux.sh", native)
            (eng / "fetch-ggml.sh").write_text("exit 0\n")
            log = root / "cmake.log"
            cmake = tools / "cmake"
            cmake.write_text(f'#!/bin/sh\necho "$*" >> "{log}"\nmkdir -p "{native / "build"}"\n')
            cmake.chmod(0o755)
            env = {"PATH": os.pathsep.join([str(tools), "/usr/bin", "/bin"]), "HOME": str(root),
                   "TENSORSHARP_GGML_NATIVE_ENABLE_CUDA": "OFF", "TENSORSHARP_GGML_NATIVE_ENABLE_VULKAN": "OFF"}
            if value is not None:
                env[VARIABLE] = value
            result = subprocess.run(["bash", str(native / "build-linux.sh"), *arguments], env=env,
                                    capture_output=True, text=True, timeout=120)
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            return log.read_text().splitlines()[0]

    def test_environment_and_flag_select_it_and_source_builds_stay_native(self):
        self.assertIn(f"-D{VARIABLE}=ON", self.configure(value="ON"))
        self.assertIn(f"-D{VARIABLE}=ON", self.configure("--portable-cpu"))
        # Passed explicitly, so a tree once built portable returns to this machine's CPU.
        self.assertIn(f"-D{VARIABLE}=OFF", self.configure())


if __name__ == "__main__":
    unittest.main()
