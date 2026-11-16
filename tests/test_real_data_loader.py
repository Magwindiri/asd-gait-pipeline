"""Thin pytest wrapper around real_data_loader's own fixture-based self
check, so `pytest` alone exercises it instead of requiring a separate
manual `python3 real_data_loader.py` run."""
from asd_gait.real_data_loader import _self_test


def test_real_data_loader_self_test_passes():
    assert _self_test() == 0
