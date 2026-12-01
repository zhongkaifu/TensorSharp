#!/usr/bin/env python3
"""Require real execution of the MLX stack lifetime tests in a focused TRX run.

dotnet test can exit successfully when every MLX test was skipped. This gate
rejects skipped, missing, duplicate, failed, or incomplete results instead of
presenting an unavailable native backend as successful hardware validation.
"""

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


PREFIX = "InferenceWeb.Tests.MlxExpertStackLifetimeTests."
REQUIRED = {
    PREFIX + "GemmaStacksRetireWithoutClearingTheOtherModelsCopiesOrRetiringTheSession",
    PREFIX + "TwoLiveStacksAtTheSameHostAddressKeepDifferentDeviceCopies",
    PREFIX + "LazyIq4NlStackCopiesRetirePerModelWhileTheSharedSessionStaysLive",
    PREFIX + "AModelKeepsDecodingWhenAnotherModelsOwnSessionRetires",
    PREFIX + "OnlyTheDevicesLastSessionAllocatorClearsItsResidentWeights",
}


def verify(path: Path) -> dict:
    root = ET.parse(path).getroot()
    results = root.findall(".//{*}UnitTestResult")
    errors = []
    for name in sorted(REQUIRED):
        found = [result for result in results if result.get("testName") == name]
        if len(found) != 1:
            errors.append(f"{name}: expected one result, found {len(found)}")
        elif found[0].get("outcome") != "Passed":
            errors.append(f"{name}: {found[0].get('outcome', 'missing outcome')}")

    # Also reject an unsuccessful extra test in the same run. Checking only the
    # three names would conceal a failed kernel parity test included in the filter.
    for result in results:
        if result.get("outcome") != "Passed" and result.get("testName") not in REQUIRED:
            errors.append(f"{result.get('testName', 'unnamed test')}: {result.get('outcome')}")
    summary = root.find(".//{*}ResultSummary")
    if summary is None or summary.get("outcome") not in ("Completed", "Passed"):
        errors.append("Missing or unsuccessful ResultSummary")
    counters = root.find(".//{*}ResultSummary/{*}Counters")
    if counters is None:
        errors.append("Missing ResultSummary/Counters")
    else:
        total = int(counters.get("total", "-1"))
        executed = int(counters.get("executed", "-1"))
        passed = int(counters.get("passed", "-1"))
        if total != len(results) or executed != total or passed != total:
            errors.append(f"Incomplete run: total={total}, executed={executed}, passed={passed}, results={len(results)}")
        for field in ("failed", "error", "timeout", "aborted", "inconclusive", "passedButRunAborted",
                      "notRunnable", "notExecuted", "disconnected", "inProgress", "pending"):
            if int(counters.get(field, "0")) != 0:
                errors.append(f"Run counter {field}={counters.get(field)}")
    if errors:
        raise ValueError("MLX hardware validation is incomplete:\n" + "\n".join(errors))
    return {"status": "passed", "required_mlx_tests": len(REQUIRED), "total_passed": len(results), "trx": str(path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trx", type=Path, help="TRX emitted by the MLX lifetime test run")
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.trx), indent=2))
    except (OSError, ET.ParseError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
