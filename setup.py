"""Packaging metadata for the JAXVacua distribution.

Purpose
-------
Declare the package name, version, project metadata and installation
dependencies used by setuptools.

Main public API
---------------
- ``setup(...)`` invocation for building and installing ``jaxvacua``.

Design notes
------------
Runtime package behaviour lives in ``jaxvacua``.  Keep this file focused on
packaging metadata and avoid importing heavy project modules here.
"""

from setuptools import setup, find_packages
from pathlib import Path

setup(
    name='jaxvacua',
    version='0.1.4',
    description='A JAX-based framework for sampling and analysing flux vacua in string theory.',
    long_description=Path('README.md').read_text(encoding='utf-8'),
    long_description_content_type='text/markdown',
    author='Andreas Schachner',
    author_email='as3475@cornell.edu',
    url='https://github.com/StringJAX/jaxvacua',
    license='GPL-3.0-or-later',
    # find_packages() picks up jaxvacua AND its subpackages (jaxvacua.conifold,
    # ...).  The old packages=['jaxvacua'] shipped a broken wheel that failed at
    # import with `ModuleNotFoundError: No module named 'jaxvacua.conifold'`.
    packages=find_packages(exclude=['tests', 'tests.*']),
    # Ship the bundled Kreuzer-Skarke model files (jaxvacua/models/h12_<N>/
    # model_<M>.p) so `FluxVacuaFinder(h12=..., model_ID=...)` works straight
    # from a PyPI install.  ``models/*/*.p`` matches the two-level layout
    # exactly (and excludes any ``.ipynb_checkpoints`` a recursive glob would
    # otherwise sweep in).
    package_data={'jaxvacua': ['models/*/*.p']},
    python_requires='>=3.12',
    install_requires=[
        'numpy',
        'scipy',
        # Below 0.12.1 for now (2026-11-27): with jax 0.12.1 the documented XLA workaround flag
        # --xla_backend_optimization_level=2 introduces the miscompilation of jax-ml/jax#42589 (see the README), and
        # the peak memory of tests/test_freezer.py triples (measured on a laptop, together with numpy 2.5.5).
        # 2026-11-30: the memory jump is jax 0.12.1's, not numpy's: in the two heaviest freezer tests, the peak
        # footprint while XLA compiles their biggest function is about 2.2 and 2.4 times as high (measured on a laptop).
        # Before raising the bound: .github/JAX_UPGRADE.md.
        'jax<0.12.1',
        'jaxlib<0.12.1',
        'optax',
        'pandas',
        'tqdm',
        'python-flint',
        'gurobipy',
        'cytools',
        'jaxpolylog>=0.4.0',
        'stringjax-tools>=0.2.0',
    ],
    extras_require={
        'notebooks': ['jupyterlab', 'ipywidgets', 'anywidget'],
        'viz': ['matplotlib', 'seaborn', 'plotly'],
        # Dependencies of the external PFV enumerator
        # (github.com/natemacfadden/pfvs), for the optional
        # jaxvacua.flux_utils <-> pfvs interop bridge.
        #
        # `pfvs` itself is deliberately NOT listed: it is not published on PyPI
        # (github-only, and it builds a Cython extension), so a bare 'pfvs'
        # requirement makes `pip install jaxvacua[pfvs]` fail to resolve.  A PEP
        # 508 direct reference (`pfvs @ git+https://...`) is not an option
        # either -- PyPI rejects direct URLs in uploaded metadata.  So this
        # extra installs everything pfvs needs, and pfvs is installed alongside:
        #
        #     pip install "jaxvacua[pfvs]"
        #     pip install "git+https://github.com/natemacfadden/pfvs"
        #
        # The bridge is guarded at runtime by `flux_utils.has_pfvs()`, so
        # jaxvacua is fully functional without it.
        'pfvs': ['latticepts', 'ortools', 'python-flint', 'matplotlib'],
        # Gurobi stays a core dependency: the default moduli sampling
        # (`data_sampler`'s interior points of the Kahler cone) needs it. The pip
        # wheel carries a size-limited licence; large models need a full (free
        # academic) one. `bounding` names it for the flux-bounding workflow and
        # keeps `pip install "jaxvacua[bounding]"` valid.
        'bounding': ['gurobipy'],
        # Everything optional (pfvs itself still from GitHub, see above).
        'all': ['jupyterlab', 'ipywidgets', 'anywidget', 'matplotlib', 'seaborn', 'plotly',
                'latticepts', 'ortools', 'python-flint', 'gurobipy'],
    },
    classifiers=[
        'License :: OSI Approved :: GNU General Public License v3 or later (GPLv3+)',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.12',
        'Programming Language :: Python :: 3.13',
        'Topic :: Scientific/Engineering :: Physics',
        'Intended Audience :: Science/Research',
    ],
)
