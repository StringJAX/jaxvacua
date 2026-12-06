# JAXVacua - Flux Vacua in String Theory with JAX

<p align="center">
    <a href="https://jaxvacua.readthedocs.io"><img src="https://readthedocs.org/projects/jaxvacua/badge/?version=latest" alt="Doc"/></a>
    <a href="https://pypi.org/project/jaxvacua/"><img src="https://img.shields.io/pypi/v/jaxvacua.svg" alt="JAXVacua"/></a>
    <a href="https://www.python.org"><img src="https://img.shields.io/badge/python-3.12%2B-blue.svg" alt="Python"/></a>
    <a href="https://github.com/StringJAX/jaxvacua/actions/workflows/ci.yml"><img src="https://github.com/StringJAX/jaxvacua/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
    <a href="https://www.gnu.org/licenses/gpl-3.0"><img src="https://img.shields.io/badge/License-GPLv3%2B-blue.svg" alt="License: GPL v3 or later"/></a>
</p>


**JAXVacua** is a Python library designed for the systematic exploration of flux vacua in string theory through the numerical analysis of supergravity scalar potentials. It leverages automatic differentiation and just-in-time compilation tools provided by the [JAX library](https://github.com/google/jax) to efficiently locate and analyse critical points of highly non-linear potentials. The package is intended to be accessible both as a high-level user-facing library and as a flexible collection of modular components that can be reused or extended for custom workflows. In particular, JAXVacua is well suited for the study of flux compactifications in string theory, where large parameter spaces and intricate scalar potentials make traditional analytic approaches challenging.


The introduction gives a summary of the physical and mathematical context and aim of the library, which serves to give a broad overview to the structure and code of the library. The tutorials show how to use the library on a code level and give several examples.

## Installation

You may want to install the code in a new virtual environment. This can be created using `python -m venv jaxvacua-env` and activated using `source jaxvacua-env/bin/activate` from within the terminal at a desired working directory.

> [!NOTE]
> If a specific version of [JAX](https://github.com/jax-ml/jax) is required, e.g. with GPU support, follow the instructions [here](https://github.com/jax-ml/jax#installation). Otherwise, by default the CPU version of JAX will be installed.


The recommended way to install the package is via [pip](https://packaging.python.org/en/latest/key_projects/#pip). Before installing, make sure your packaging tools are up to date by running:

`pip install --upgrade pip setuptools`

Next, choose the installation method that best fits your use case:

- **Editable install directly from GitHub:** 
  If you only want to use the package or make light modifications, you can install it directly from the repository with:
  `pip install -e git+https://github.com/StringJAX/jaxvacua.git#egg=jaxvacua`

- **Editable install from a local clone (recommended for development):**  
  If you plan to actively develop or experiment with the code, first download or clone the repository. Then navigate to the root directory of the project in a terminal and run:
  `pip install -e .`  
  The `-e` (editable) option ensures that any local code changes take effect immediately without requiring reinstallation.

- **Optional extras:** `viz`, `notebooks` and `pfvs` add plotting, Jupyter and the dependencies of the pfvs bridge; `all` installs every extra. `bounding` names Gurobi (`gurobipy`), which is already a core dependency: the default moduli sampling uses it. Its pip wheel carries a size-limited licence; large models need a full (free academic) Gurobi licence.


## Requirements

Currently, the code supports Python versions `>= 3.12`, both with and without JAX GPU support.

The required packages, which are listed in `setup.py`, are automatically installed with the above installation process. Otherwise, they have to be installed manually.


> [!NOTE]
> JAXVacua defaults to `float64` (double precision) but also supports `float32` via `jvc.set_precision("float32")` or the `JAXVACUA_PRECISION=float32` environment variable. On Apple Silicon, [JAX Metal](https://developer.apple.com/metal/jax/) does not currently support complex-number operations, so `jaxvacua` detects a Metal backend on import and transparently falls back to the CPU backend for the complex-arithmetic code paths. A dedicated conda environment is provided in [environment_metal.yml](environment_metal.yml).

> [!WARNING]
> **Known XLA CPU miscompilation ([jax-ml/jax#42589](https://github.com/jax-ml/jax/issues/42589)).** On CPU, the compiled Kähler metric can be wrong (by about 34 % in the test case) when its inverse is computed in the same `jit`; `inverse_kahler_metric`, `scalar_potential`, `hessian` and `mass_matrix` can then be wrong, while `kahler_potential`, `kahler_metric` and `DW` were correct in the case studied.
> - **Without a workaround flag** the error was observed on macOS arm64 with jax/jaxlib 0.8.0, 0.8.1, 0.10.0, 0.10.1, 0.11.2 and 0.12.0.1, and on Linux with 0.11.0; 0.4.35 and 0.7.2 were correct (macOS). With 0.12.1 the test case is correct without a flag (macOS arm64 and Linux). Other versions and platforms are untested.
> - **`import jaxvacua` sets a workaround itself** with jaxlib 0.8.0 up to (not including) 0.12.1: it puts `--xla_backend_optimization_level=2` first in `XLA_FLAGS`, unless `XLA_FLAGS` already sets a workaround or another optimisation level (then it leaves your setting alone, and warns in the second case) or names a flags file (left alone, with a warning). JAX reads `XLA_FLAGS` when its backend starts, which any computation, array or `jax.devices()` does (`import jax` alone does not), so this works only if the backend has not started before the import; otherwise jaxvacua warns. Child processes inherit the setting. The flag removed the error in the test case with 0.8.1, 0.10.0 (also on a JAXVacua model), 0.10.1, 0.11.0 (Linux) and 0.12.0.1 (macOS unless stated), and `tests/test_freezer.py` passed with it on 0.12.0.1 (macOS); the other versions are untested with it.
> - **To set a workaround yourself** (for example when JAX has started before jaxvacua is imported): set `XLA_FLAGS=--xla_disable_hlo_passes=algsimp` **before** JAX starts. It was correct with every version above, including 0.12.1 (on macOS arm64, and on Linux in the canary run of 2026-12-06); compiling and running can be slower.
> - **Do not use `XLA_FLAGS=--xla_backend_optimization_level=2` with jax 0.12.1:** there it *introduces* the error (macOS arm64 and Linux, 2026-11-27). It was correct with 0.8.1, 0.10.0 (also on a JAXVacua model), 0.10.1 and 0.12.0.1 (macOS), and with 0.11.0 (Linux).
> - **Until this is resolved, JAXVacua requires jax and jaxlib below 0.12.1** (`setup.py`). What moving past it involves, and why the bound exists (also memory on CI): [`.github/JAX_UPGRADE.md`](.github/JAX_UPGRADE.md).
>
> `tests/test_xla_cpu_miscompile.py` fails where its reduced case is miscompiled after `import jaxvacua` or with a documented flag; a pass is not proof that every JAXVacua graph compiles correctly.



## Documentation

The documentation of this repository is generated with [sphinx](https://www.sphinx-doc.org/en/master/). Following the installation of the `jaxvacua` package, install the additional requirements in [documentation/requirements.txt](documentation/requirements.txt) by running `pip install -r documentation/requirements.txt` from the repository root. Then `cd documentation && make html` generates the html version, which is placed in [documentation/build/html](documentation/build/html).


## Quick start

A geometry can be loaded in several ways — pick whichever is most convenient:

**1. Bundled local models.** A small selection of Kreuzer-Skarke (`KS`) and complete-intersection (`CICY`) models ships with the package under [jaxvacua/models/](jaxvacua/models/), indexed by $h^{1,2}$ and a `model_ID`:

```python
import jaxvacua as jvc
model = jvc.FluxEFT(h12=2, model_ID=1)
```

**2. Directly from CYTools.** Given a [`cytools.CalabiYau`](https://cy.tools) object, the topological data at LCS is extracted automatically:

```python
# Assuming `cy` is a cytools.CalabiYau object
tree = jvc.lcs_tree.from_cytools(cy, maximum_degree=1)
model = jvc.FluxEFT(lcs_tree=tree)
```

**3. From the CY database (new).** The [`cy-database`](https://huggingface.co/datasets/aschachner/cy-database) HuggingFace dataset hosts precomputed topological data for millions of Calabi-Yau geometries. The database stack lives in the [`stringforge`](https://github.com/StringJAX/stringforge) umbrella package: `TDFDatabase` / `CICYDatabase` for pure I/O, and `LCSDatabase` for ready-to-use `FluxVacuaFinder` instances. The interface downloads only the catalog (~10 MB) upfront and pulls individual model shards on demand:

```python
from stringforge.lcs_database import LCSDatabase
db = LCSDatabase(dataset="tdf")
df = db.query(h12=2, has_conifolds=True)             # catalog-only filter
model = db.load_model(ks_id=int(df.iloc[0]["ks_id"]),
                      triang_id=int(df.iloc[0]["triang_id"]),
                      include_gv=True, include_conifolds=True)
```

For offline / HPC use, pass `offline=True`; cached shards are then served locally. Flux-vacuum solutions can be stored in a local vacua vault and, optionally, pushed to the community [`vacua_vault`](https://huggingface.co/datasets/aschachner/vacua_vault) repository. The database stack, the `vacua_vault` subpackage, and the corresponding tutorials live in the sibling [`stringforge`](https://github.com/StringJAX/stringforge) package — see `stringforge/documentation/source/tutorials/database_and_infrastructure/` for the full walkthrough.


## Repository structure

    .
    ├── jaxvacua/                       # main package
    │   ├── __init__.py                 # backend detection, precision setup (float32/float64)
    │   ├── periods.py                  # period vector, prepotential, Kähler potential
    │   ├── css.py                      # complex structure sector (Kähler geometry, gauge kinetic matrix)
    │   ├── flux_eft.py                 # FluxEFT: superpotential, F-terms, scalar potential, Hessian
    │   ├── flux_vacua_finder.py        # FluxVacuaFinder: Newton solver, vacuum sampling
    │   ├── flux_bounding.py            # bounded_fluxes: flux enumeration, cluster parallelisation
    │   ├── flux_utils.py               # PFV algebra (flux ↔ PFV ↔ moduli)
    │   ├── sampling.py                 # moduli / flux sampling, ISD sampling
    │   ├── freezer.py                  # Freezer / ConifoldFreezer: light-field EFT
    │   ├── conifold/                   # conifold-limit subpackage
    │   │   ├── coni.py                 #   Conifold class
    │   │   ├── coniLCS_prepotential.py #   coniLCS-limit prepotential
    │   │   ├── conifold_utils.py       #   basis changes, find_conifolds, helpers
    │   │   └── zcf_solver.py           #   conifold-coordinate z_cf solver
    │   ├── hypergeometric_models.py    # closed-form hypergeometric one-modulus models
    │   ├── lcs.py                      # lcs_tree: topological data container
    │   ├── cytools_interface.py        # CYTools interface
    │   ├── util.py                     # utilities (pytree flatten/unflatten, IO helpers)
    │   └── models/                     # bundled pre-computed model data (grouped by h12)
    ├── documentation/
    │   ├── source/
    │   │   ├── intro/                  # physics / maths background
    │   │   ├── applications/           # papers using jaxvacua
    │   │   ├── notebooks/              # tutorials (quickstart + 4 thematic subdirs)
    │   │   └── jaxvacua.*.rst          # API reference pages
    │   ├── build/                      # generated html (gitignored)
    │   └── requirements.txt
    ├── tests/                          # pytest suite (test_periods, test_css, test_flux_eft, ...)
    ├── setup.py
    ├── environment.yml                 # conda env (CPU)
    ├── environment_metal.yml           # conda env (Apple Silicon, falls back to CPU for complex)
    ├── pytest.ini
    ├── CHANGELOG.md
    ├── CITATION.cff
    ├── LICENSE
    └── README.md

> [!NOTE]
> The database stack (`TDFDatabase` / `CICYDatabase` / `LCSDatabase`) and
> the `vacua_vault` can be found in the sibling [`stringforge`](https://github.com/StringJAX/stringforge) package.

Tutorials are grouped by theme under [documentation/source/notebooks/](documentation/source/notebooks/):

    notebooks/
    ├── quickstart.ipynb                # shortest end-to-end workflow
    ├── 01_basics/                      # JAX intro, jaxvacua overview, CYTools interface
    ├── 02_vacuum_finding/              # flux vacua finder, ISD sampling, flux bounding
    ├── 03_geometry_and_limits/         # moduli limits, conifolds, hypergeometric models
    └── 04_analysis_and_pipelines/      # freezer, visualisation, Hessian, landscape statistics



## Contact

For questions or feedback, please get in touch: <as3475@cornell.edu>.

## License

JAXVacua is released under the [GNU General Public License v3.0](LICENSE).

## Citation

If you find this software useful, please cite the following paper:

```bibtex
@article{Dubey:2023dvu,
    author = "Dubey, Abhishek and Krippendorf, Sven and Schachner, Andreas",
    title = "{JAXVacua \textemdash{} a framework for sampling string vacua}",
    eprint = "2306.06160",
    archivePrefix = "arXiv",
    primaryClass = "hep-th",
    doi = "10.1007/JHEP12(2023)146",
    journal = "JHEP",
    volume = "12",
    pages = "146",
    year = "2023"
}
```
