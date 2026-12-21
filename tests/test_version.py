import importlib.metadata
import re
from unittest import TestCase

import pytest

import diffprivlib

# Excluded from the default pytest run (see addopts in pyproject.toml); run with `pytest -m version`
pytestmark = pytest.mark.version


class TestVersion(TestCase):
    def test_version_is_str(self):
        self.assertIsInstance(diffprivlib.__version__, str)

    def test_version_is_pep440(self):
        from packaging.version import Version  # raises InvalidVersion if malformed

        Version(diffprivlib.__version__)

    def test_version_matches_installed_metadata(self):
        self.assertEqual(diffprivlib.__version__, importlib.metadata.version("diffprivlib"))

    def test_version_not_fallback(self):
        # "0.0.0" means the package metadata wasn't found, or git history/tags were unavailable at build time
        self.assertNotEqual(diffprivlib.__version__, "0.0.0")

    def test_no_local_version_segment(self):
        # PyPI rejects local versions ("+abc123"); guards `metadata = false` in pyproject.toml
        self.assertIsNone(re.search(r"\+", diffprivlib.__version__))
