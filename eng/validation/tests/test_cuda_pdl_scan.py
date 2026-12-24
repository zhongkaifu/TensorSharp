# Copyright (c) Zhongkai Fu. All rights reserved.
# Licensed under the BSD-3-Clause license in the repository root.
"""cuda-pdl-scan.py on hand-written cuobjdump text: what it reports, what it follows, and its exit codes."""
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parent.parent / "cuda-pdl-scan.py"
SPEC = importlib.util.spec_from_file_location("cuda_pdl_scan", TOOL)
SCAN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCAN)


def sass(name, *code):
    """One kernel in cuobjdump -sass form; an entry ending in ':' is a label."""
    lines, address = [f"\t\tFunction : {name}\n", '\t.headerflags\t@"EF_CUDA_SM120"\n'], 0
    for text in code:
        if text.endswith(":"):
            lines.append(text + "\n")
            continue
        lines.append(f"        /*{address:04x}*/                   {text} ;          /* 0x0000000000000000 */\n")
        address += 16
    return lines


def early(*code):
    found = SCAN.check("k", sass("k", *code)[2:])
    return found if found is None else [text for _, text in found]


LOAD, CONSTANT_LOAD = "LDG.E R0, desc[UR4][R2.64]", "LDG.E.128.CONSTANT R8, desc[UR4][R6.64]"


class CudaPdlScan(unittest.TestCase):
    def test_a_load_behind_the_wait_is_fine(self):
        self.assertEqual([], early("LDC R1, c[0x0][0x37c]", "ACQBULK", LOAD, "STG.E desc[UR4][R4.64], R0", "EXIT", "BRA 0x50"))

    def test_a_load_moved_above_the_wait_is_reported(self):
        self.assertEqual([CONSTANT_LOAD], early(CONSTANT_LOAD, "ACQBULK", LOAD, "EXIT"))

    def test_stores_atomics_and_asynchronous_copies_count(self):
        for access in ("STG.E desc[UR4][R4.64], R0", "ATOMG.ADD RZ, R0, desc[UR4][R4.64], R1", "LDGSTS.E.BYPASS.128 [R13], desc[UR8][R6.64]"):
            self.assertEqual([access], early(access, "ACQBULK", "EXIT"))
        self.assertEqual([], early("LDGDEPBAR", "LDL R3, [R1]", "LDS R3, [R2]", "ACQBULK", "EXIT"))   # no global memory

    def test_a_branch_around_the_wait_is_followed(self):
        code = ("ISETP.NE.AND P0, PT, R3, RZ, PT", "@P0 BRA `(.L_x_1)", "ACQBULK", ".L_x_1:", LOAD, "EXIT")
        self.assertEqual([LOAD], early(*code))
        self.assertEqual([LOAD], early(code[0], "@P0 BRA 0x30", "ACQBULK", LOAD, "EXIT"))   # the address form

    def test_a_block_placed_behind_the_exit_is_not_early(self):
        # The entry jumps over a block that only runs after the wait; its lower address does not make it early.
        self.assertEqual([], early("BRA `(.L_x_2)", ".L_x_1:", LOAD, "EXIT", ".L_x_2:", "ACQBULK", "BRA `(.L_x_1)"))

    def test_a_predicated_wait_may_be_passed(self):
        self.assertEqual([LOAD], early("@P0 ACQBULK", LOAD, "EXIT"))
        self.assertEqual([], early("@PT ACQBULK", LOAD, "EXIT"))

    def test_a_kernel_without_a_wait_takes_no_part(self):
        self.assertIsNone(SCAN.check("k", sass("k", LOAD, "EXIT")[2:]))

    def test_exit_codes(self):
        clean, racing = sass("clean", "ACQBULK", LOAD, "EXIT"), sass("racing", LOAD, "ACQBULK", "EXIT")
        for lines, arguments, code in ((clean, [], 0), (clean + racing, [], 1), (clean + racing, ["--allow", "^rac"], 0),
                                       (sass("plain", LOAD, "EXIT"), [], 2)):
            with tempfile.TemporaryDirectory() as directory:
                text, out = Path(directory, "k.sass"), Path(directory, "k.json")
                text.write_text("".join(lines))
                run = subprocess.run([sys.executable, str(TOOL), "--sass", str(text), "--json", str(out), *arguments],
                                     capture_output=True, text=True)
                self.assertEqual(code, run.returncode, run.stdout + run.stderr)
                self.assertEqual(lines.count("\t.headerflags\t@\"EF_CUDA_SM120\"\n"), len(json.loads(out.read_text())))


if __name__ == "__main__":
    unittest.main()
