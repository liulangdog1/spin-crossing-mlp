"""Test options. Tests marked "slow" run quantum chemistry (PySCF); they are skipped unless pytest gets
--run-slow or the environment variable SPIN_CROSSING_RUN_SLOW is 1."""
import os

import pytest


def pytest_addoption(parser):
    parser.addoption("--run-slow", action="store_true", default=False,
                     help="also run the slow PySCF regression tests (about 15 minutes on 8 cores)")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: runs PySCF calculations on Fe(CO)5 (minutes to tens of minutes)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-slow") or os.environ.get("SPIN_CROSSING_RUN_SLOW") == "1":
        return
    skip = pytest.mark.skip(reason="slow PySCF test; use --run-slow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
