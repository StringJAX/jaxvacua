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

"""Set the XLA flag that avoids a known CPU miscompilation before JAX starts (jax-ml/jax#42589).

Purpose
-------
With jaxlib 0.8.0 to 0.12.0.1, XLA's CPU compiler can miscompile the Kähler metric when its inverse is computed in
the same ``jit``; ``inverse_kahler_metric``, ``scalar_potential``, ``hessian`` and ``mass_matrix`` can then be wrong
(README, 'Requirements'; ``tests/test_xla_cpu_miscompile.py``). The flag ``--xla_backend_optimization_level=2``
removed the error in the test case with 0.8.1, 0.10.0 (also on a JAXVacua model), 0.10.1, 0.11.0 (Linux) and
0.12.0.1 (macOS unless stated), and ``tests/test_freezer.py`` passed with it on 0.12.0.1 (macOS); on the other
affected versions it is untested, and the canary test checks the installed one. With 0.12.1 the case is correct
without a flag and the same flag *introduces* the error. ``apply`` adds the flag where the installed jaxlib needs it,
and warns where it cannot help or where a flag would do harm.

Main public API
---------------
- ``apply``: called by ``jaxvacua/__init__.py`` before JAX's backend starts. Returns a short word saying what it did.

Design notes
------------
- **When.** JAX reads ``XLA_FLAGS`` once, when its backend starts (any computation, array or ``jax.devices()``;
  ``import jax`` alone does not), and ``jaxvacua/__init__.py`` starts it. So ``apply`` changes ``XLA_FLAGS`` only if
  no backend has started; otherwise it warns.
- **How XLA reads ``XLA_FLAGS``** (measured with jaxlib 0.12.0.1). A value that does not start with ``-`` is the
  name of a file holding the flags; ``apply`` leaves such a value alone, and warns where the installed jaxlib needs
  the flag, since a flag put in front would stop XLA from reading the file. Otherwise XLA stops at the first token
  that does not start with ``--``, so only the tokens before it count, and the flag is put first. When the
  optimisation level is given twice, XLA takes the last value, so the last one counts here too; values that
  ``--xla_disable_hlo_passes`` names accumulate. Tokens are split at whitespace: XLA keeps a quoted value whole,
  which ``apply`` does not parse, so it can misread ``XLA_FLAGS`` that contain quotes.
- **The user's choice wins.** A workaround the user set (either one) or another optimisation level is left alone.
- **Why this flag.** It is the flag CI sets, and ``--xla_disable_hlo_passes=algsimp`` was slower in the one
  measurement made (2026-11-13): first-call time on a JAXVacua model with JAX 0.10.0 was 396 s with algsimp off,
  266 s by default and 236 s with this flag.
- **Which versions.** The error was observed with 0.8.0 to 0.12.0.1. A release between 0.12.0.1 and 0.12.1, which
  ``setup.py`` allows, is treated the same (an assumption); below 0.8.0 and from 0.12.1 nothing is set. The version
  read is jaxlib's, which holds the compiler. Before moving past the bound: ``.github/JAX_UPGRADE.md``.
- **Side effects.** The flag applies to the whole process and to child processes, which inherit ``os.environ``, and
  probably to XLA's GPU backends too (not verified). Results can differ from unflagged runs at round-off.
- This module imports nothing from JAX at import time.
"""

import importlib.metadata
import os
import sys
import warnings

FLAG = "--xla_backend_optimization_level=2"
_LEVEL = "--xla_backend_optimization_level="
_ALGSIMP = "--xla_disable_hlo_passes="
AFFECTED_FROM = (0, 8, 0)  # the first version observed to miscompile without a flag
FLAG_HARMFUL_FROM = (0, 12, 1)  # from here FLAG introduces the error (tested with 0.12.1); apply sets it below this
_SEE = "see the JAXVacua README, 'Requirements'"


def _version_tuple(text: str) -> tuple:
    """``"0.12.0.1"`` -> ``(0, 12, 0, 1)``; a part's trailing non-digits (``rc1``, ``.dev``) are dropped."""
    out = []
    for part in text.split("."):
        digits = ""
        for ch in part:
            if not ch.isdigit():
                break
            digits += ch
        if not digits:
            break
        out.append(int(digits))
    return tuple(out)


def _installed_jaxlib() -> tuple | None:
    """The installed jaxlib's version as a tuple, or None if it cannot be read (then ``apply`` does nothing)."""
    try:
        return _version_tuple(importlib.metadata.version("jaxlib"))
    except Exception:  # not installed, or broken metadata: never let the import of jaxvacua fail here
        return None


def _backend_started() -> bool:
    """Whether a JAX backend has started in this process (then ``XLA_FLAGS`` can no longer take effect)."""
    if "jax" not in sys.modules:
        return False
    try:
        from jax._src import xla_bridge
        return bool(xla_bridge.backends_are_initialized())
    except Exception:  # private API: if it is missing, assume not started; setting the variable is then harmless
        return False


def _read_tokens(xla_flags: str) -> list[str]:
    """The tokens of a flag string that XLA reads: those before the first one that does not start with ``--``."""
    tokens = []
    for token in xla_flags.split():
        if not token.startswith("--"):
            break
        tokens.append(token)
    return tokens


def _has_algsimp(tokens: list[str]) -> bool:
    """Whether a ``--xla_disable_hlo_passes`` token among ``tokens`` names the pass ``algsimp``."""
    return any(t.startswith(_ALGSIMP) and "algsimp" in t[len(_ALGSIMP):].split(",") for t in tokens)


def _last_level(tokens: list[str]) -> str | None:
    """The last ``--xla_backend_optimization_level`` token, the one XLA uses, or None."""
    levels = [t for t in tokens if t.startswith(_LEVEL)]
    return levels[-1] if levels else None


def _warn(message: str) -> None:
    warnings.warn(message, RuntimeWarning, stacklevel=4)  # 1 _warn, 2 apply, 3 jaxvacua/__init__, 4 the importer


def apply() -> str:
    """Add ``FLAG`` to ``XLA_FLAGS`` where the installed jaxlib needs it; warn where it cannot or where a flag harms.

    Returns ``"set"``, ``"already set"``, ``"not needed"``, ``"user choice"``, ``"flags file"``, ``"too late"`` or
    ``"harmful flag"``.
    """
    version = _installed_jaxlib()
    if version is None:
        return "not needed"
    current = os.environ.get("XLA_FLAGS", "")
    shown = ".".join(map(str, version))
    is_file = bool(current.strip()) and not current.lstrip().startswith("-")
    tokens = [] if is_file else _read_tokens(current)
    if version >= FLAG_HARMFUL_FROM:
        if _last_level(tokens) == FLAG and not _has_algsimp(tokens):  # with algsimp too it was correct (0.12.1)
            _warn(f"XLA_FLAGS sets {FLAG}, which with jaxlib {shown} introduces a miscompilation of the Kähler metric "
                  f"and its inverse on CPU (jax-ml/jax#42589). Remove it, or use --xla_disable_hlo_passes=algsimp; "
                  f"{_SEE}.")
            return "harmful flag"
        return "not needed"
    if version < AFFECTED_FROM:
        return "not needed"
    if is_file:
        _warn(f"XLA_FLAGS names a flags file, which jaxvacua does not read. With jaxlib {shown} the Kähler metric and "
              f"its inverse can be miscompiled on CPU (jax-ml/jax#42589) unless the file sets {FLAG} or "
              f"--xla_disable_hlo_passes=algsimp; {_SEE}.")
        return "flags file"
    level = _last_level(tokens)
    if _has_algsimp(tokens) or level == FLAG:
        return "already set"
    if level is not None:
        _warn(f"XLA_FLAGS sets {level}, which jaxvacua leaves alone. With jaxlib {shown} the Kähler metric and its "
              "inverse were miscompiled on CPU at the default level (jax-ml/jax#42589); the documented workarounds "
              f"are {FLAG} and --xla_disable_hlo_passes=algsimp; {_SEE}.")
        return "user choice"
    if _backend_started():
        _warn(f"With jaxlib {shown} the Kähler metric and its inverse can be miscompiled on CPU (jax-ml/jax#42589), "
              "and JAX has already started, so jaxvacua cannot set the workaround. Set "
              f"XLA_FLAGS=--xla_disable_hlo_passes=algsimp (or {FLAG}) before JAX starts, or import jaxvacua first; "
              f"{_SEE}.")
        return "too late"
    os.environ["XLA_FLAGS"] = f"{FLAG} {current.strip()}".strip()
    return "set"
