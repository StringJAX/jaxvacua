# Moving jaxvacua to jax/jaxlib 0.12.1 or later

Written 2026-11-30 at the maintainer's request, so that the jax bound can be raised later without re-deriving why it
is there. jaxvacua requires jax and jaxlib below 0.12.1 (`setup.py`), and CI pins 0.12.0.1
(`.github/constraints-ci.txt`).

## Why the bound exists

**1. An XLA CPU miscompilation ([jax-ml/jax#42589](https://github.com/jax-ml/jax/issues/42589)).** When a Kähler
metric and its inverse are computed in the same `jit`, the compiled metric can be wrong: by 34 % (relative error
0.34) in the canary's test case (`tests/test_xla_cpu_miscompile.py`). The results with each setting of `XLA_FLAGS`:

| jax/jaxlib | no flag | `--xla_backend_optimization_level=2` | `--xla_disable_hlo_passes=algsimp` |
|---|---|---|---|
| 0.4.35, 0.7.2 (macOS) | correct | not needed | not needed |
| 0.8.0, 0.8.1, 0.10.0, 0.10.1, 0.11.2, 0.12.0.1 (macOS); 0.11.0 (Linux) | **wrong** | correct with 0.8.1, 0.10.0, 0.10.1, 0.12.0.1 (macOS) and 0.11.0 (Linux); not tested with the others | correct with each |
| 0.12.1 | correct (macOS, Linux) | **wrong** (macOS, Linux) | correct (macOS, Linux) |

Versions not in the table are untested.
- `import jaxvacua` sets level 2 itself for jaxlib 0.8.0 up to (not including) 0.12.1 (`jaxvacua/_xla_workaround.py`).
- CI sets level 2 for every job (`XLA_FLAGS` in `.github/workflows/ci.yml`).
- The flag was chosen over algsimp because it was faster in the one timing made (2026-11-13, jax 0.10.0, first call
  on a JAXVacua model): 236 s with level 2, 266 s with no flag and 396 s with algsimp off.

**2. Memory on the 16 GB CI runners.** From 22 to 27 Nov, CI used jax 0.12.1, and four Full suites were stopped:
exit 137 or 143, or "the runner lost communication", which fits running out of memory. Measured on a laptop with
macOS's footprint(1), in MB as it reports them (whole GB above about 10 GB):
- `tests/test_freezer.py` as a whole peaks at 12,288 to 19,456 MB with jax 0.12.1 (four runs), against 5,749 to
  6,441 MB with 0.12.0.1 (three runs). This holds with or without the flag, and with numpy 2.5.4 or 2.5.5.
- In the two heaviest tests, each run alone, the peak falls while XLA compiles one large function, in both versions:

  | test (function compiled at the peak) | 0.12.0.1 | 0.12.1 |
  |---|---|---|
  | `TestPFVEFTConiLCS::test_eom_mode_solves_full_moduli_eom` (`_ddV_x_light_autodiff`) | 5,574 MB, compile about 70 s | 12,288 MB, compile about 90 s |
  | `TestPFVEFTLCS::test_DW_light_length1_and_DW_x_light_length2` (`newton_method_flux_vacua`) | 3,641 MB, compile about 25 s | 8,669 MB, compile about 55 s |

  Just before these compiles the footprint was 0.6 to 1.1 GB, and outside all compiles it stayed below 2.5 GB.
- So the extra memory is taken while compiling. Running the compiled programs ends too soon after the compile for the
  footprint samples (every 2 s) to show it; XLA plans at most about 6 MB of temporaries for it (generated-code size
  is not reported on CPU). This is shown for these two tests; for the other tests it is inferred. Which XLA change
  causes it is not known.

## Where the version-dependent settings are

| file | setting | what changes when moving to a newer jax |
|---|---|---|
| `setup.py` | `jax<0.12.1`, `jaxlib<0.12.1`, and the comment above them | raise or remove the bound |
| `.github/constraints-ci.txt` | the pins of jax, jaxlib, numpy and ml_dtypes, and the dated notes | raise the pins to the versions tested; add a dated note |
| `.github/workflows/ci.yml` | `XLA_FLAGS: "--xla_backend_optimization_level=2"`, and the comment block above it | **must change from 0.12.1 on**: remove the line, or use `--xla_disable_hlo_passes=algsimp` |
| `jaxvacua/_xla_workaround.py` | `FLAG`, `AFFECTED_FROM`, `FLAG_HARMFUL_FROM` | from `FLAG_HARMFUL_FROM` on, nothing is set and a level-2 setting draws a warning. Adjust this if the new version needs a flag again |
| `tests/test_xla_cpu_miscompile.py` | `_WORKAROUNDS`, `_APPLY_CASES` | add the cases for the new version |
| `.github/jax_canary_report.py` | `REVIEWED_JAX` | set it to the newest release once its result is read; the script follows ci.yml's `XLA_FLAGS`, or its absence, by itself |
| `README.md`, section "Requirements"; `CHANGELOG.md` | the version lists and the bound | update them |
| job scripts that set the flag | `XLA_FLAGS=--xla_backend_optimization_level=2` | remove it, or use algsimp, before they run jax 0.12.1 or later |

## Steps

1. **Read the weekly canary.** In the Actions tab, open the latest run of "JAX canary (newest jax)", or start one by
   hand. The run never fails; a jax newer than `REVIEWED_JAX` adds a second warning. Its summary, and its
   "JAX canary" annotation other than that second warning, start with the versions and a verdict for a fresh
   process (GitHub may list its own annotations first, such as a Node.js 20 deprecation warning), for example:

   > In a fresh process: no flag: correct; --xla_disable_hlo_passes=algsimp: correct;
   > --xla_backend_optimization_level=2: WRONG or failed.

   That example is the result for jax 0.12.1 on macOS and, in the canary's first run on GitHub's ubuntu-latest
   runner (2026-12-06), on Linux. The verdicts come from the canary's fresh-interpreter tests, which ignore
   `XLA_FLAGS`. "WRONG or failed" also covers a fresh interpreter that did not run (for example, XLA aborting on an
   unknown flag): look at the failed tests before deciding. The tables below the verdict
   list the failed tests, without `XLA_FLAGS` and with CI's. For jaxlib below `FLAG_HARMFUL_FROM`, the run without
   `XLA_FLAGS` already has level 2, because `import jaxvacua` sets it.
2. **Choose the setting for the new version from the verdict:**
   - no flag correct: CI and job scripts need no flag (remove level 2 if it is wrong for that version);
   - no flag wrong, level 2 correct: level 2 is needed for the new version but stays harmful for 0.12.1. Either
     `_xla_workaround.py` sets it for the new version and still not for 0.12.1 (a version list or a second range,
     not a moved `FLAG_HARMFUL_FROM`), or `setup.py` excludes 0.12.1 (`!=0.12.1`). Its `_APPLY_CASES` for 0.12.1
     must still pass;
   - no flag and level 2 wrong, algsimp correct: use algsimp in CI, and make `_xla_workaround.py` set it;
   - nothing correct: stay on the bound.
3. **Measure memory** before raising the CI pins. Run `tests/test_freezer.py` with the new version, measure its
   peak, and check that the Full suites fit the 16 GB runners. The canary says nothing about memory.
4. **Change every row of the table** in one commit, and add a CHANGELOG entry.
5. **Validate:**
   - the canary on the new version and on 0.12.0.1, which users may still have;
   - the mutation check of `_xla_workaround.py`: each of its branches must make a test fail when it is mutated;
   - a green CI run.
6. **Environments on jax 0.8.0 to 0.12.0.1** (for example 0.10.0) are not affected by the bound until they are
   upgraded. There, jaxvacua e008a04a or later sets level 2 at import, and job scripts may set it too (see the
   table's last row).
