"""Setup for hydratica-repro.  Metadata lives in pyproject.toml; this file only wires up the
optional C++/Cython kernel (see hydratica/cpp/build.py)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from setuptools import setup  # noqa: E402

from hydratica.cpp.build import setup_kwargs  # noqa: E402

setup(**setup_kwargs())
