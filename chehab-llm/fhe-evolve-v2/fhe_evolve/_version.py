"""Version information for the ``fhe-evolve`` package.

This module is the single source of truth for the package version. It is
imported by ``fhe_evolve/__init__.py`` and re-exported as
``fhe_evolve.__version__`` so library users and CLI consumers can query a
stable version string without parsing ``pyproject.toml``.

Where it fits in the algorithm:
    Pure metadata. The evolutionary loop never reads this value; it only
    surfaces in user-facing logs / ``--version`` style flags.

Talks to:
    - ``fhe_evolve.__init__``: imports ``__version__`` for re-export.
"""

# ``__version__`` follows PEP 440 (semver-compatible). Bump on each release.
# Kept in sync with the ``[project].version`` field in pyproject.toml.
__version__ = "0.1.0"
