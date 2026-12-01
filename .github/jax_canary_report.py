# Copyright 2024 Andreas Schachner
#
# This file is part of JAXVacua.
#
# JAXVacua is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# JAXVacua is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with JAXVacua. If not, see <https://www.gnu.org/licenses/>.

"""Run the XLA canary on the installed jax and report what it found (for .github/workflows/jax-canary.yml).

Purpose
-------
CI pins jax (``.github/constraints-ci.txt``), so it does not see newer releases. The weekly workflow installs the
newest jax and runs ``tests/test_xla_cpu_miscompile.py`` through this script: once without ``XLA_FLAGS``, as users
get it, and once more with the ``XLA_FLAGS`` of ``.github/workflows/ci.yml`` if that file sets any. The script writes
a table and a verdict to ``$GITHUB_STEP_SUMMARY`` (when set) and one annotation: a notice when no test failed, a
warning naming the failed tests otherwise. What a result means for the pins: ``.github/JAX_UPGRADE.md``.

Main public API
---------------
- ``main``: run and report; its return value is the exit status (0 or 1).
- ``verdicts``: from the first run's results, whether a fresh process is correct with no flag and with each
  documented flag.

Design notes
------------
- **Exit status.** 0 when the canary ran, whatever it found; 1 when pytest could not run (an exit status other than
  0 or 1, no report, or no test collected). The workflow tolerates both, so that the run never fails.
- **A new release.** When the installed jax is newer than ``REVIEWED_JAX`` (compared with ``packaging.version``, so
  pre-releases count as older), an extra warning says so. After reviewing that release (``JAX_UPGRADE.md``), set
  ``REVIEWED_JAX`` to it.
- **Verdicts** come from the canary's fresh-interpreter tests, which strip ``XLA_FLAGS`` and set their own:
  - ``test_workaround_flag_removes_miscompile`` is skipped when, without a flag, the metric computed with its inverse
    is correct (its relative error is below the canary's tolerance);
  - ``test_workaround_flag_introduces_no_miscompile[flag]`` passes when that flag gives the correct result.

  A test also fails when its fresh interpreter does not run (for example, an unknown flag makes XLA abort), so a
  verdict "wrong or failed" names the failed tests to look at.

  The in-process test of the first run is not used for the no-flag verdict: ``import jaxvacua`` may set
  ``--xla_backend_optimization_level=2`` itself (``jaxvacua/_xla_workaround.py``).
- ``XLA_FLAGS`` is read from ci.yml, not copied, so that a change there is followed here. A file without an
  ``XLA_FLAGS:`` line means that CI sets none.
"""

import importlib.metadata
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

from packaging.version import Version  # a dependency of pytest

TEST = "tests/test_xla_cpu_miscompile.py"
CI_WORKFLOW = ".github/workflows/ci.yml"
REVIEWED_JAX = "0.12.1"  # the newest jax whose canary result has been read and acted on (2026-11-30)
_REMOVES = "test_workaround_flag_removes_miscompile"
_INTRODUCES = "test_workaround_flag_introduces_no_miscompile"


def ci_xla_flags(path=CI_WORKFLOW):
    """The ``XLA_FLAGS`` value that ci.yml sets, or None if it sets none.

    Accepts ``XLA_FLAGS: "v"``, ``'v'`` or ``v``, with an optional trailing comment. Two different values are an error.
    """
    pattern = r"""^[ \t]*XLA_FLAGS:[ \t]*(?:"([^"]*)"|'([^']*)'|([^\s#'"][^#\n]*?))[ \t]*(?:#[^\n]*)?$"""
    with open(path) as fh:
        values = {next(g for g in m.groups() if g is not None) for m in re.finditer(pattern, fh.read(), re.M)}
    if len(values) > 1:
        raise SystemExit(f"{path} sets XLA_FLAGS to more than one value: {sorted(values)}")
    value = values.pop() if values else ""
    return value or None


def run_canary(xla_flags):
    """Run the test file once with ``XLA_FLAGS`` set to ``xla_flags`` (unset if None).

    Returns ``{"failed": [...], "skipped": [...], "passed": [...]}`` with test names. Raises SystemExit when pytest
    could not run the file.
    """
    env = {k: v for k, v in os.environ.items() if k != "XLA_FLAGS"}
    if xla_flags:
        env["XLA_FLAGS"] = xla_flags
    with tempfile.TemporaryDirectory() as tmp:
        report = os.path.join(tmp, "report.xml")
        status = subprocess.run([sys.executable, "-m", "pytest", TEST, "-q", "-p", "no:cacheprovider",
                                 f"--junitxml={report}"], env=env).returncode
        if status not in (0, 1) or not os.path.exists(report):
            raise SystemExit(f"pytest could not run the canary (exit status {status}, XLA_FLAGS={xla_flags!r})")
        result = {"passed": [], "failed": [], "skipped": []}
        for case in ET.parse(report).getroot().iter("testcase"):
            if case.find("failure") is not None or case.find("error") is not None:
                result["failed"].append(case.get("name"))
            elif case.find("skipped") is not None:
                result["skipped"].append(case.get("name"))
            else:
                result["passed"].append(case.get("name"))
    if not any(result.values()):
        raise SystemExit(f"pytest collected no canary test (XLA_FLAGS={xla_flags!r})")
    if status == 1 and not result["failed"]:
        result["failed"].append(f"(pytest exit status 1 without a failed test; XLA_FLAGS={xla_flags!r})")
    return result


def verdicts(result):
    """Whether a fresh process is correct with no flag and with each flag the canary tests, from one run's result."""
    names = [n for kind in result.values() for n in kind]
    removes = [n for n in names if n.startswith(_REMOVES + "[")]
    out = {"no flag": None if not removes else all(n in result["skipped"] for n in removes)}
    for name in names:
        if name.startswith(_INTRODUCES + "["):
            out[name[len(_INTRODUCES) + 1:-1]] = name in result["passed"]
    return out


def versions():
    """The installed versions of jax, jaxlib, numpy and ml_dtypes ("missing" if not installed)."""
    out = {}
    for pkg in ("jax", "jaxlib", "numpy", "ml_dtypes"):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = "missing"
    return out


def annotation(kind, message):
    """One GitHub annotation line; % and line breaks escaped as the runner requires."""
    message = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    return f"::{kind} title=JAX canary::{message}"


def main():
    flags = ci_xla_flags()
    runs = {"without XLA_FLAGS": run_canary(None)}
    if flags:
        runs[f"with CI's XLA_FLAGS={flags}"] = run_canary(flags)
    found = verdicts(runs["without XLA_FLAGS"])
    word = {True: "correct", False: "WRONG or failed", None: "not determined"}
    verdict = "; ".join(f"{setting}: {word[ok]}" for setting, ok in found.items())
    v = versions()
    installed = ", ".join(f"{k} {x}" for k, x in v.items())
    rows = ["| run | passed | failed | skipped | failed tests |", "|---|---|---|---|---|"]
    for label, r in runs.items():
        rows.append(f"| {label} | {len(r['passed'])} | {len(r['failed'])} | {len(r['skipped'])} | "
                    f"{', '.join(r['failed']) or '-'} |")
    note = "" if flags else "ci.yml sets no XLA_FLAGS, so there is no second run."
    summary = "\n".join([f"## XLA canary on {installed}", "", f"In a fresh process: {verdict}.", "", *rows, "", note,
                         "What this means for the pins: `.github/JAX_UPGRADE.md`."])
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as fh:
            fh.write(summary + "\n")
    print(summary)
    failures = {label: r["failed"] for label, r in runs.items() if r["failed"]}
    if failures:
        detail = "; ".join(f"{label}: {len(f)} failed ({', '.join(f)})" for label, f in failures.items())
        print(annotation("warning", f"{installed}. In a fresh process: {verdict}. {detail}. "
                                    "See .github/JAX_UPGRADE.md."))
    else:
        skipped = sum(len(r["skipped"]) for r in runs.values())
        print(annotation("notice", f"{installed}. In a fresh process: {verdict}. No canary test failed "
                                   f"({skipped} skipped). See .github/JAX_UPGRADE.md before raising the pins."))
    if v["jax"] != "missing" and Version(v["jax"]) > Version(REVIEWED_JAX):
        print(annotation("warning", f"jax {v['jax']} is newer than the last reviewed release ({REVIEWED_JAX}): read "
                                    "this run's result, follow .github/JAX_UPGRADE.md, then set REVIEWED_JAX in "
                                    ".github/jax_canary_report.py."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
