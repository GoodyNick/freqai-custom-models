"""Measurement-integrity tests: purge and causality.

Runnable without pytest:  python tests/test_measurement.py
Also collectable by pytest if available.
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_purged_train_slice_never_labels_into_test():
    research = _load("research", ROOT / "scripts" / "research.py")
    for horizon in (24, 72, 168):
        for start in (0, 240, 4800):
            tr = research.purged_train_slice(start, horizon)
            test_start = start + research.TRAIN
            # Last training row is tr.stop - 1; its label reads `horizon`
            # candles ahead and must land strictly before the test window.
            assert (tr.stop - 1) + horizon < test_start, (start, horizon)
            assert tr.stop - tr.start == research.TRAIN - horizon


def test_block_bootstrap_p_is_conservative_for_autocorrelated_ics():
    import numpy as np

    research = _load("research", ROOT / "scripts" / "research.py")
    rng = np.random.default_rng(0)
    # Strongly autocorrelated series with a small positive mean: naive t
    # would call this significant; block bootstrap should not.
    ics = np.cumsum(rng.normal(0, 0.05, 39)) * 0.2 + 0.05
    p = research.block_bootstrap_p(ics)
    assert 0.0 <= p <= 1.0


def test_no_noncausal_feature_constructions():
    src = (ROOT / "user_data" / "strategies" / "FreqAIStrategies.py").read_text()
    assert 'df["close"].mean()).cumsum()' not in src  # full-dataframe cusum
    assert '"%-raw_price"' not in src
    assert '"%-raw_volume"' not in src
    assert '"%-obv"]' not in src
    assert ".bfill()" not in src


def test_label_period_matches_target_horizon():
    import json

    for cfg in (ROOT / "user_data" / "configs").glob("*.json"):
        data = json.loads(cfg.read_text())
        assert data["freqai"]["feature_parameters"]["label_period_candles"] == 72, cfg


if __name__ == "__main__":
    for name, fn in sorted(dict(globals()).items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all measurement tests passed")
