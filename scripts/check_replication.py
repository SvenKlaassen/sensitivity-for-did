"""Local replication check: tests, smoke determinism, and table re-rendering.

Run from the repository root::

    uv run python scripts/check_replication.py

It writes only to a temporary directory (or to ``--keep DIR``) and takes about
five minutes on a single core:

1. ``pytest`` on ``tests/``.
2. The smoke study (``simulations/config/smoke.yaml``) twice; the CSVs of
   the two runs must be byte-identical (the determinism contract).
3. Every committed LaTeX table under ``tables/`` is re-rendered from the
   committed results (``results/oracle``, ``results/sweep_dgp1*``,
   ``applications/dobkin/**/tables``) and must match
   byte for byte up to line endings (the table writers use the platform's text
   mode, so Windows writes CRLF; git stores LF, see ``.gitattributes``).

Exits with status 1 if any step fails.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SWEEPS = ("sweep_dgp1", "sweep_dgp1_nyt", "sweep_dgp1_seq", "sweep_dgp1_seq_nyt")
SMOKE_CONFIG = Path("simulations/config/smoke.yaml")
TABLES = Path("tables")


def _python(*args: str | Path) -> subprocess.CompletedProcess[str]:
    """Run ``python *args`` in this environment; raise with its output on failure."""
    cmd = [sys.executable, *map(str, args)]
    print("  $ python", " ".join(cmd[1:]), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout[-4000:], proc.stderr[-4000:], sep="\n", file=sys.stderr)
        raise RuntimeError(f"command failed with exit code {proc.returncode}")
    return proc


def _read(path: Path, normalize_eol: bool) -> bytes:
    data = path.read_bytes()
    return data.replace(b"\r\n", b"\n") if normalize_eol else data


def _compare(
    expected: Path, actual: Path, pattern: str, normalize_eol: bool = False
) -> list[str]:
    """Byte-compare the files matching ``pattern`` under two directory trees."""
    exp = {p.relative_to(expected) for p in expected.rglob(pattern)}
    act = {p.relative_to(actual) for p in actual.rglob(pattern)}
    problems = [f"missing: {p.as_posix()}" for p in sorted(exp - act)]
    problems += [f"extra: {p.as_posix()}" for p in sorted(act - exp)]
    problems += [
        f"differs: {p.as_posix()}"
        for p in sorted(exp & act)
        if _read(expected / p, normalize_eol) != _read(actual / p, normalize_eol)
    ]
    if not exp:
        problems.append(f"no {pattern} files found under {expected}")
    return problems


def check_tests(_: Path) -> list[str]:
    proc = _python("-m", "pytest", "-q", "tests")
    print("  " + proc.stdout.strip().splitlines()[-1])
    return []


def check_smoke_determinism(work: Path) -> list[str]:
    runs = [work / "smoke_a", work / "smoke_b"]
    for out in runs:
        _python("scripts/run_sweep.py", "--config", SMOKE_CONFIG, "--out-dir", out)
    return _compare(runs[0], runs[1], "*.csv")


def check_tables(work: Path) -> list[str]:
    tables = work / "tables"
    for sweep in SWEEPS:
        _python(
            "scripts/generate_coverage_tables.py",
            "--results",
            Path("results") / sweep,
            "--out-tables",
            tables / sweep,
        )
    _python(
        "scripts/generate_summary_tables.py",
        "--results",
        *(Path("results") / sweep for sweep in SWEEPS),
        "--out",
        tables / "summary",
    )
    _python(
        "scripts/compute_oracle_params.py",
        "--tables-only",
        "--out-tables",
        tables / "oracle",
    )
    _python("scripts/generate_application_tables.py", "--out", tables / "dobkin")
    return _compare(TABLES, tables, "*.tex", normalize_eol=True)


STEPS = (
    ("tests", check_tests),
    ("smoke study is deterministic", check_smoke_determinism),
    ("tables re-render from committed results", check_tables),
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--keep",
        type=Path,
        default=None,
        help="Write the regenerated outputs to this directory and keep them.",
    )
    args = parser.parse_args()
    if not SMOKE_CONFIG.exists():
        parser.error("run from the repository root")

    with tempfile.TemporaryDirectory(prefix="check_replication_") as tmp:
        work = args.keep or Path(tmp)
        work.mkdir(parents=True, exist_ok=True)
        results: list[tuple[str, bool]] = []
        for name, step in STEPS:
            print(f"\n[{name}]", flush=True)
            start = time.perf_counter()
            try:
                problems = step(work)
            except RuntimeError as err:
                problems = [str(err)]
            for problem in problems:
                print(f"  {problem}")
            ok = not problems
            elapsed = time.perf_counter() - start
            print(f"  {'PASS' if ok else 'FAIL'} ({elapsed:.0f} s)", flush=True)
            results.append((name, ok))

    print("\nSummary")
    for name, ok in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    return 0 if all(ok for _, ok in results) else 1


if __name__ == "__main__":
    sys.exit(main())
