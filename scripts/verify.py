#!/usr/bin/env python
"""
Self-checks that do not need market data.

    python scripts/verify.py

Covers the two invariants that are easy to break when editing the model:

1. `make_windows()` returns exactly one window per input row, so predictions stay
   aligned with the strategy dataframe.
2. The trainer survives a save/load round trip when imported the way FreqAI
   imports it (by file path, without registering in sys.modules).
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "user_data" / "freqaimodels" / "LSTMRegressor.py"


def load_like_freqai():
    """Reproduce FreqAI's loader: spec_from_file_location without sys.modules."""
    spec = importlib.util.spec_from_file_location(MODEL_PATH.stem, str(MODEL_PATH))
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_windows(mod) -> None:
    for rows, feats in ((1, 3), (17, 5), (256, 11)):
        x = torch.randn(rows, feats)
        for window in (1, 2, 24):
            out = mod.make_windows(x, window)
            assert out.shape == (rows, window, feats), (
                f"expected {(rows, window, feats)}, got {tuple(out.shape)}"
            )
    print("ok  make_windows preserves row count")


def check_forward(mod) -> None:
    net = mod.LSTMNetwork(7, hidden_dim=16, num_layers=2, dropout=0.1)
    net.eval()
    with torch.no_grad():
        y = net(mod.make_windows(torch.randn(42, 7), 24))
    assert y.shape == (42, 1), tuple(y.shape)
    print("ok  forward returns one value per row")


def check_roundtrip(mod) -> None:
    net = mod.LSTMNetwork(7, hidden_dim=16, num_layers=2, dropout=0.1)
    trainer = mod.LSTMNetworkTrainer(
        model=net,
        optimizer=torch.optim.AdamW(net.parameters()),
        criterion=torch.nn.SmoothL1Loss(),
        device="cpu",
        data_convertor=mod.DefaultPyTorchDataConvertor(),
        window_size=24,
        model_meta_data={"arch": net.arch, "window_size": 24},
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.zip"
        trainer.save(path)
        checkpoint = torch.load(path, weights_only=False)
        restored = checkpoint["pytrainer"].load_from_checkpoint(checkpoint)

    assert type(restored).__name__ == "LSTMNetworkTrainer"
    assert type(restored.model).__name__ == "LSTMNetwork"
    assert restored.window_size == 24
    assert restored.model.arch == net.arch
    print("ok  save/load round trip preserves architecture")


def main() -> int:
    mod = load_like_freqai()
    check_windows(mod)
    check_forward(mod)
    check_roundtrip(mod)
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
