"""Run pytest repeatedly and summarize per-test flake counts."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections import Counter

_FAILED_RE = re.compile(r"^FAILED\s+(\S+)", re.MULTILINE)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run pytest N times to detect flaky tests.")
    parser.add_argument("--runs", type=int, default=10, help="Number of pytest runs.")
    parser.add_argument(
        "--path",
        default=None,
        help="Optional pytest target path (e.g. tests/test_ws_llm.py).",
    )
    args = parser.parse_args()

    runs = max(1, int(args.runs))
    cmd = [sys.executable, "-m", "pytest", "-q", "--tb=short"]
    if args.path:
        cmd.append(str(args.path))

    passed = 0
    failed = 0
    flaky_counts: Counter[str] = Counter()

    for idx in range(1, runs + 1):
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            passed += 1
        else:
            failed += 1
            combined = f"{proc.stdout}\n{proc.stderr}"
            names = _FAILED_RE.findall(combined)
            if names:
                for name in names:
                    flaky_counts[name] += 1
            else:
                flaky_counts[f"<run_{idx}_exit_{proc.returncode}>"] += 1
            print(f"run {idx}/{runs}: FAILED ({', '.join(names) or proc.returncode})")

    print(f"flake_check: runs={runs} pass={passed} fail={failed}")
    if flaky_counts:
        print("failed_tests:")
        for name, count in flaky_counts.most_common():
            print(f"  {count}x {name}")
        return 1
    print("failed_tests: none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
