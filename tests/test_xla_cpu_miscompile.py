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
with 0.11.0. Other versions and platforms are untested. Reported upstream:
https://github.com/jax-ml/jax/issues/42589 ``jit(metric)`` alone agrees with eager evaluation, and in
the larger case this was reduced from, eager evaluation agrees with an
independent 60-digit computation. A pass shows only that this reduced
graph compiles correctly, not that every JAXVacua graph does.

Main public API
---------------
- ``test_metric_and_inverse_jit_matches_eager``: the compiled pair agrees
  with eager evaluation in this process. It fails on an affected JAX unless a
  workaround flag was set in ``XLA_FLAGS`` before JAX was imported.
- ``test_workaround_flag_removes_miscompile``: in a fresh interpreter, the
  error appears without a flag and each documented workaround flag removes
  it; skipped where JAX does not miscompile this graph.

Design notes
------------
``XLA_FLAGS`` is read once, when JAX initialises its backend, so the
workaround test runs the program in a subprocess. The program is a string,
so both tests run exactly the same code.
"""

import functools
import json
import os
import subprocess
import sys

import pytest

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

_WORKAROUNDS = ("--xla_backend_optimization_level=2", "--xla_disable_hlo_passes=algsimp")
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


def _errors_in_fresh_interpreter(flag):
    env = {key: value for key, value in os.environ.items() if key != "XLA_FLAGS"}
    env.update({"JAX_PLATFORMS": "cpu", **({"XLA_FLAGS": flag} if flag else {})})
    code = _PROGRAM + "\nimport json; print(json.dumps(miscompile_errors()))\n"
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
