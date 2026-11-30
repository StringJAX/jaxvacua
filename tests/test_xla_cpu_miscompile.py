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

"""Canary for an XLA CPU miscompilation of Kähler metrics and their inverses.

Purpose
-------
Detect a compiler defect under which JAXVacua's ``inverse_kahler_metric``,
``scalar_potential``, ``hessian`` and ``mass_matrix`` can be wrong on CPU. The program
below is reduced from ``kahler_metric`` in the LCS limit: a cubic
prepotential with dynamic intersection-number indices inside an inner
``jax.jit``, its holomorphic gradient, the periods and
``K = -log(-i Π̄ᵀ Σ Π)``. ``jacrev`` of ``grad`` gives the metric, which is
inverted in the same ``jit``. On macOS arm64 the compiled metric is about
34 % wrong with jax/jaxlib 0.8.0, 0.8.1, 0.10.0, 0.10.1, 0.11.2 and
0.12.0.1, and correct with 0.4.35 and 0.7.2; on Linux it is equally wrong
with 0.11.0. With 0.12.1 it is correct without a flag, but the flag
``--xla_backend_optimization_level=2`` introduces the error (macOS arm64 and
Linux, 2026-11-27). Other versions and platforms are untested. Reported upstream:
https://github.com/jax-ml/jax/issues/42589 ``jit(metric)`` alone agrees with eager evaluation, and in
the larger case this was reduced from, eager evaluation agrees with an
independent 60-digit computation. A pass shows only that this reduced
graph compiles correctly, not that every JAXVacua graph does.

Main public API
---------------
- ``test_metric_and_inverse_jit_matches_eager``: the compiled pair agrees
  with eager evaluation in this process. It fails on an affected JAX unless a
  flag that works for this version is in ``XLA_FLAGS`` when JAX's backend
  starts (with jax 0.12.1, ``--xla_backend_optimization_level=2`` causes the
  failure instead). This module imports jaxvacua, which sets the flag where
  the installed jaxlib needs it, so without ``XLA_FLAGS`` the test checks that
  setting.
- ``test_workaround_flag_removes_miscompile``: in a fresh interpreter, the
  error appears without a flag and each documented workaround flag removes
  it; skipped where JAX does not miscompile this graph.
- ``test_workaround_flag_introduces_no_miscompile``: in a fresh interpreter,
  each documented workaround flag gives the correct result, also where JAX is
  correct without a flag; a flag must never introduce the error.
- ``test_import_of_jaxvacua_gives_correct_metric``: in a fresh interpreter
  without ``XLA_FLAGS``, ``import jaxvacua`` (which sets the workaround where
  the installed jaxlib needs it) makes the compiled pair correct, also when JAX
  was imported first.
- ``test_import_after_jax_started_warns``: if JAX's backend has already
  started (here by ``jax.devices()``), ``import jaxvacua`` cannot set the flag
  and warns where it would have set it, at the importing line.
- ``test_apply``: each branch of ``jaxvacua._xla_workaround.apply``.

Design notes
------------
``XLA_FLAGS`` is read once, when JAX initialises its backend, so the
workaround test runs the program in a subprocess. The program is a string,
so both tests run exactly the same code. The ``import jaxvacua`` tests run
it after that import, in the same subprocess; their known answer is the
eager evaluation, which agrees with and without the flag to round-off
(1e-17 relative).
"""

import functools
import importlib.metadata
import json
import os
import subprocess
import sys
import warnings

import pytest

from jaxvacua import _xla_workaround

_PROGRAM = r'''
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

# In the larger reproducer this was cut from, each of these was needed to
# trigger the defect, so do not simplify them away: the inner
# jit on F, the indices and sigma as dynamic arguments, the all-zero
# quadratic term, and the inverse in the same jit as the metric.
@jax.jit
def F(idx, z):
    return -idx[3] * z[idx[0]] * z[idx[1]] * z[idx[2]] / 6. + jnp.dot(jnp.zeros((2, 2)) @ z, z) / 2.

dF = jax.grad(F, argnums=1, holomorphic=True)

def periods(idx, z):
    f, df = F(idx, z), dF(idx, z)
    return jnp.concatenate((jnp.array([2 * f - z @ df]), df, jnp.ones(1), z))

def K(idx, sigma, z, zc):
    return -jnp.log(-1j * periods(idx, zc) @ (sigma @ periods(idx, z)))

metric = jax.jacrev(jax.grad(K, argnums=2, holomorphic=True), argnums=3, holomorphic=True)

def metric_and_inverse(*args):
    g = metric(*args)
    return g, jnp.linalg.inv(g)

def miscompile_errors():
    """Relative errors of compiled metric (alone, and with its inverse) against eager evaluation."""
    idx = jnp.array([0, 0, 1, 6], dtype=jnp.int32)
    sigma = jnp.array([[0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1],
                       [-1, 0, 0, 0, 0, 0], [0, -1, 0, 0, 0, 0], [0, 0, -1, 0, 0, 0]], dtype=jnp.int32)
    z = jnp.array([0.3 + 1.5j, 0.03 + 1.5j])
    args = (idx, sigma, z, z.conj())
    with jax.default_device(jax.devices("cpu")[0]):
        with jax.disable_jit():
            eager = np.asarray(metric(*args))
        alone = np.asarray(jax.jit(metric)(*args))
        pair, _ = jax.jit(metric_and_inverse)(*args)
    rel = lambda x: float(np.linalg.norm(np.asarray(x) - eager) / np.linalg.norm(eager))
    return {"jax": jax.__version__, "alone": rel(alone), "pair": rel(pair)}
'''

_WORKAROUNDS = ("--xla_disable_hlo_passes=algsimp", "--xla_backend_optimization_level=2")  # the README's first
_TOLERANCE = 1e-12


def test_metric_and_inverse_jit_matches_eager():
    namespace = {}
    exec(_PROGRAM, namespace)
    errors = namespace["miscompile_errors"]()
    assert errors["alone"] < _TOLERANCE, errors
    assert errors["pair"] < _TOLERANCE, (
        f"XLA CPU miscompiles the Kähler metric when its inverse is computed in the same jit "
        f"(jax {errors['jax']}, relative error {errors['pair']:.3g}). Results of inverse_kahler_metric, "
        f"scalar_potential, hessian and mass_matrix can then be wrong. Set XLA_FLAGS={_WORKAROUNDS[0]} "
        f"before importing JAX; see the README, 'Requirements'.")


_IMPORT_JAXVACUA = r'''
import warnings as _warnings
with _warnings.catch_warnings(record=True) as _caught:
    _warnings.simplefilter("always")
    import jaxvacua
_warned = [str(w.message) for w in _caught if "jax-ml/jax#42589" in str(w.message)]
_warned_at = [w.filename for w in _caught if "jax-ml/jax#42589" in str(w.message)]
_jaxvacua_file = jaxvacua.__file__
'''
# The child imports the jaxvacua this process imported (pytest may have put the repository first on sys.path), unless
# that copy is installed in site-packages, where the child finds it anyway.
_JAXVACUA_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(_xla_workaround.__file__)))
_JAXVACUA_FILE = os.path.join(_JAXVACUA_ROOT, "jaxvacua", "__init__.py")


@functools.lru_cache(maxsize=None)
def _errors_in_fresh_interpreter(flag, prelude=""):
    """Run ``prelude`` and then the program in a fresh interpreter, with ``XLA_FLAGS`` set to ``flag`` (unset if None).

    Returns the program's errors, plus ``XLA_FLAGS`` as the program saw it, and from the prelude the workaround's
    warnings, the files they point to and the jaxvacua imported.
    """
    env = {key: value for key, value in os.environ.items() if key != "XLA_FLAGS"}
    env.update({"JAX_PLATFORMS": "cpu", **({"XLA_FLAGS": flag} if flag else {})})
    if not {"site-packages", "dist-packages"} & set(_JAXVACUA_ROOT.split(os.sep)):
        env["PYTHONPATH"] = os.pathsep.join([_JAXVACUA_ROOT] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    code = (prelude + _PROGRAM + "\nimport json, os\nprint(json.dumps({**miscompile_errors(), "
            "\"xla_flags\": os.environ.get(\"XLA_FLAGS\"), \"warnings\": globals().get(\"_warned\", []), "
            "\"warned_at\": globals().get(\"_warned_at\", []), "
            "\"jaxvacua_file\": globals().get(\"_jaxvacua_file\")}))\n")
    run = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.strip(), f"no output from the subprocess; stderr: {run.stderr[-2000:]}"
    return json.loads(run.stdout.strip().splitlines()[-1])


@functools.lru_cache(maxsize=1)
def _unflagged_errors():
    return _errors_in_fresh_interpreter(None)


@pytest.mark.parametrize("flag", _WORKAROUNDS)
def test_workaround_flag_removes_miscompile(flag):
    unflagged = _unflagged_errors()
    if unflagged["pair"] < _TOLERANCE:
        pytest.skip(f"jax {unflagged['jax']} compiles this graph correctly without a flag; nothing to remove")
    errors = _errors_in_fresh_interpreter(flag)
    assert errors["alone"] < _TOLERANCE and errors["pair"] < _TOLERANCE, (flag, errors)


@pytest.mark.parametrize("flag", _WORKAROUNDS)
def test_workaround_flag_introduces_no_miscompile(flag):
    """A documented flag gives the correct result whether or not this JAX miscompiles the graph without a flag. With
    jax 0.12.1 this fails for ``--xla_backend_optimization_level=2``, which introduces the error there."""
    errors = _errors_in_fresh_interpreter(flag)
    assert errors["alone"] < _TOLERANCE and errors["pair"] < _TOLERANCE, (
        f"XLA_FLAGS={flag} gives a wrong compiled Kähler metric (jax {errors['jax']}; relative error "
        f"{errors['alone']:.3g} alone, {errors['pair']:.3g} with its inverse in the same jit); see the README, "
        "'Requirements'.")


def _jaxvacua_sets_flag():
    """Whether ``apply`` sets the flag for the installed jaxlib (it reads the version the same way)."""
    version = _xla_workaround._version_tuple(importlib.metadata.version("jaxlib"))
    return _xla_workaround.AFFECTED_FROM <= version < _xla_workaround.FLAG_HARMFUL_FROM


@pytest.mark.parametrize("prelude", ["", "import jax\n"], ids=["jaxvacua first", "jax imported first"])
def test_import_of_jaxvacua_gives_correct_metric(prelude):
    errors = _errors_in_fresh_interpreter(None, prelude + _IMPORT_JAXVACUA)
    assert os.path.samefile(errors["jaxvacua_file"], _JAXVACUA_FILE), errors
    assert errors["warnings"] == [], errors
    assert errors["xla_flags"] == (_xla_workaround.FLAG if _jaxvacua_sets_flag() else None), errors
    assert errors["alone"] < _TOLERANCE and errors["pair"] < _TOLERANCE, (
        f"After import jaxvacua the compiled Kähler metric is wrong (jax {errors['jax']}, XLA_FLAGS "
        f"{errors['xla_flags']!r}; relative error {errors['alone']:.3g} alone, {errors['pair']:.3g} with its inverse).")


def test_import_after_jax_started_warns():
    errors = _errors_in_fresh_interpreter(None, "import jax\njax.devices()\n" + _IMPORT_JAXVACUA)
    assert errors["xla_flags"] is None, errors
    assert os.path.samefile(errors["jaxvacua_file"], _JAXVACUA_FILE), errors
    if _jaxvacua_sets_flag():
        assert len(errors["warnings"]) == 1 and "already started" in errors["warnings"][0], errors
        assert errors["warned_at"] == ["<string>"], errors  # the warning points at the line that imports jaxvacua
    else:
        assert errors["warnings"] == [], errors


_FLAG = _xla_workaround.FLAG
_APPLY_CASES = [
    # (installed jaxlib, XLA_FLAGS before, backend started, result, XLA_FLAGS after, words of the warning or None)
    ((0, 12, 0, 1), None, False, "set", _FLAG, None),
    ((0, 8, 0), None, False, "set", _FLAG, None),
    ((0, 12, 0, 2), None, False, "set", _FLAG, None),  # between 0.12.0.1 and 0.12.1: treated as affected
    ((0, 12, 0, 1), "--xla_dump_to=d", False, "set", f"{_FLAG} --xla_dump_to=d", None),
    ((0, 12, 0, 1), "  --xla_dump_to=d", False, "set", f"{_FLAG} --xla_dump_to=d", None),  # leading spaces: no file
    ((0, 12, 0, 1), f"--xla_dump_to=d x {_FLAG}", False, "set",
     f"{_FLAG} --xla_dump_to=d x {_FLAG}", None),  # XLA stops reading at "x"
    ((0, 12, 0, 1), _FLAG, False, "already set", _FLAG, None),
    ((0, 12, 0, 1), f"--xla_dump_to=d {_FLAG}", False, "already set", f"--xla_dump_to=d {_FLAG}", None),
    ((0, 12, 0, 1), _FLAG, True, "already set", _FLAG, None),  # set before JAX started: no warning
    ((0, 12, 0, 1), f"--xla_backend_optimization_level=3 {_FLAG}", False, "already set",
     f"--xla_backend_optimization_level=3 {_FLAG}", None),  # the last level counts
    ((0, 12, 0, 1), "--xla_disable_hlo_passes=cse,algsimp", False, "already set",
     "--xla_disable_hlo_passes=cse,algsimp", None),
    ((0, 12, 0, 1), "--xla_backend_optimization_level=3", False, "user choice",
     "--xla_backend_optimization_level=3", "which jaxvacua leaves alone"),
    ((0, 12, 0, 1), "--xla_dump_to=d --xla_backend_optimization_level=3", False, "user choice",
     "--xla_dump_to=d --xla_backend_optimization_level=3", "which jaxvacua leaves alone"),
    ((0, 12, 0, 1), f"{_FLAG} --xla_backend_optimization_level=3", False, "user choice",
     f"{_FLAG} --xla_backend_optimization_level=3", "which jaxvacua leaves alone"),  # the last level counts
    ((0, 12, 0, 1), "/path/to/flags.txt", False, "flags file", "/path/to/flags.txt", "flags file"),
    ((0, 12, 0, 1), None, True, "too late", None, "already started"),
    ((0, 7, 2), None, False, "not needed", None, None),
    ((0, 12, 1), None, False, "not needed", None, None),
    ((0, 13, 0), "--xla_disable_hlo_passes=algsimp", False, "not needed", "--xla_disable_hlo_passes=algsimp", None),
    ((0, 12, 1), _FLAG, False, "harmful flag", _FLAG, "introduces a miscompilation"),
    ((0, 12, 1), f"{_FLAG} --xla_disable_hlo_passes=algsimp", False, "not needed",
     f"{_FLAG} --xla_disable_hlo_passes=algsimp", None),  # correct with both (jaxlib 0.12.1, macOS)
    ((0, 12, 1), f"{_FLAG} --xla_backend_optimization_level=3", False, "not needed",
     f"{_FLAG} --xla_backend_optimization_level=3", None),  # level 3 is the one XLA uses
    (None, None, False, "not needed", None, None),
]


@pytest.mark.parametrize("version, before, started, result, after, warning", _APPLY_CASES)
def test_apply(monkeypatch, version, before, started, result, after, warning):
    monkeypatch.setattr(_xla_workaround, "_installed_jaxlib", lambda: version)
    monkeypatch.setattr(_xla_workaround, "_backend_started", lambda: started)
    if before is None:
        monkeypatch.delenv("XLA_FLAGS", raising=False)
    else:
        monkeypatch.setenv("XLA_FLAGS", before)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert _xla_workaround.apply() == result
    assert os.environ.get("XLA_FLAGS") == after
    messages = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
    assert (messages == []) if warning is None else (len(messages) == 1 and warning in messages[0]), messages


@pytest.mark.parametrize("text, expected", [("0.12.0.1", (0, 12, 0, 1)), ("0.12.1rc1", (0, 12, 1)),
                                            ("0.8.0.dev20251010", (0, 8, 0)), ("0.4.35", (0, 4, 35))])
def test_version_tuple(text, expected):
    assert _xla_workaround._version_tuple(text) == expected


def test_installed_jaxlib_reads_jaxlib(monkeypatch):
    """The compiler is in jaxlib, whose version may differ from jax's (jax 0.12.0.1 allows jaxlib 0.11.2)."""
    versions = {"jax": "0.12.1", "jaxlib": "0.12.0.1"}
    monkeypatch.setattr(_xla_workaround.importlib.metadata, "version", lambda name: versions[name])
    assert _xla_workaround._installed_jaxlib() == (0, 12, 0, 1)


def test_installed_jaxlib_survives_broken_metadata(monkeypatch):
    def broken(name):
        raise ValueError("broken metadata")
    monkeypatch.setattr(_xla_workaround.importlib.metadata, "version", broken)
    assert _xla_workaround._installed_jaxlib() is None
