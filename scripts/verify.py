#!/usr/bin/env python
"""
Self-checks that do not need market data.

    python scripts/verify.py

Covers the invariants that are easy to break when editing a model:

1. `make_windows()` returns exactly one window per input row, so predictions stay
   aligned with the strategy dataframe.
2. The network returns the expected number of outputs per row.
3. Quantile models emit ordered quantiles for arbitrary inputs.
4. The TCN conv stack is causal: perturbing future timesteps must not change
   earlier hidden states (a symmetric-padding TCN fails this).
5. A trainer survives a save/load round trip when imported the way FreqAI
   imports it (by file path, without registering in sys.modules).
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "user_data" / "freqaimodels"


def load_like_freqai(name: str):
    """Reproduce FreqAI's loader: spec_from_file_location without sys.modules."""
    path = MODELS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(path.stem, str(path))
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_windows(mod, name: str) -> None:
    for rows, feats in ((1, 3), (17, 5), (256, 11)):
        x = torch.randn(rows, feats)
        for window in (1, 2, 24):
            out = mod.make_windows(x, window)
            assert out.shape == (rows, window, feats), (
                f"{name}: expected {(rows, window, feats)}, got {tuple(out.shape)}"
            )
    print(f"ok  {name}: make_windows preserves row count")


def check_lstm(mod, name: str) -> None:
    net = mod.LSTMNetwork(7, hidden_dim=16, num_layers=2, dropout=0.1)
    net.eval()
    with torch.no_grad():
        y = net(mod.make_windows(torch.randn(42, 7), 24))
    assert y.shape == (42, 1), tuple(y.shape)
    print(f"ok  {name}: forward returns one value per row")

    trainer = mod.LSTMNetworkTrainer(
        model=net,
        optimizer=torch.optim.AdamW(net.parameters()),
        criterion=torch.nn.SmoothL1Loss(),
        device="cpu",
        data_convertor=mod.DefaultPyTorchDataConvertor(),
        window_size=24,
        model_meta_data={"arch": net.arch, "window_size": 24},
    )
    _roundtrip(trainer, mod, name)


def check_tcn(mod, name: str) -> None:
    net = mod.TCNNetwork(7, num_channels=8, num_levels=4, kernel_size=3, dropout=0.1)
    net.eval()
    with torch.no_grad():
        y = net(mod.make_windows(torch.randn(42, 7), 64))
    assert y.shape == (42, 3), tuple(y.shape)
    print(f"ok  {name}: forward returns three quantiles per row")

    # Ordering must hold by construction (softplus offsets), for any input.
    with torch.no_grad():
        big = net(mod.make_windows(torch.randn(512, 7) * 50.0, 64))
    assert torch.all(big[:, 0] <= big[:, 1] + 1e-6), "q_low exceeded q_med"
    assert torch.all(big[:, 1] <= big[:, 2] + 1e-6), "q_med exceeded q_high"
    print(f"ok  {name}: quantiles are ordered for arbitrary inputs")
    print(f"ok  {name}: receptive field = {net.receptive_field} candles")

    # Output depends on the latest candle.
    x = torch.randn(1, 64, 7)
    with torch.no_grad():
        a = net(x)
        x2 = x.clone()
        x2[:, -1, :] += 5.0
        b = net(x2)
    assert not torch.allclose(a, b), "model ignored the most recent candle"
    print(f"ok  {name}: output depends on the latest candle")

    # Causality proper: perturbing future timesteps must not change earlier
    # hidden states. The head only reads the last timestep, so probe the conv
    # stack directly. Symmetric padding leaks future into past and fails here.
    def hidden(seq: torch.Tensor) -> torch.Tensor:
        h = net.input_proj(seq.transpose(1, 2))
        for block in net.blocks:
            h = block(h)
        return h

    seq = torch.randn(2, 64, 7)
    cut = 40
    seq2 = seq.clone()
    seq2[:, cut:, :] += 5.0
    with torch.no_grad():
        h1, h2 = hidden(seq), hidden(seq2)
    assert torch.allclose(h1[:, :, :cut], h2[:, :, :cut], atol=1e-6), (
        "future timesteps changed earlier hidden states: padding is not causal"
    )
    assert not torch.allclose(h1[:, :, cut:], h2[:, :, cut:]), (
        "perturbation had no effect at all; causality check is vacuous"
    )
    print(f"ok  {name}: conv stack is causal (future cannot change past)")

    # Two convs per block: RF = 1 + 2*(k-1)*(2^L - 1) = 61 at k=3, L=4.
    assert net.receptive_field == 61, net.receptive_field
    print(f"ok  {name}: receptive field accounts for both convs per block")

    trainer = mod.TCNTrainer(
        model=net,
        optimizer=torch.optim.AdamW(net.parameters()),
        device="cpu",
        data_convertor=mod.DefaultPyTorchDataConvertor(),
        window_size=64,
        model_meta_data={"arch": net.arch, "window_size": 64},
    )
    _roundtrip(trainer, mod, name)

    loss = mod.pinball_loss(
        torch.tensor([[0.1], [0.5], [0.9]]), torch.tensor([0.5, 0.5, 0.5])
    )
    assert loss.item() >= 0, loss
    print(f"ok  {name}: pinball loss computes ({loss.item():.4f})")


def _roundtrip(trainer, mod, name: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.zip"
        trainer.save(path)
        checkpoint = torch.load(path, weights_only=False)
        restored = checkpoint["pytrainer"].load_from_checkpoint(checkpoint)
    assert type(restored).__name__ == type(trainer).__name__
    assert restored.model.arch == trainer.model.arch
    print(f"ok  {name}: save/load round trip preserves architecture")


CHECKS = {
    "LSTMRegressor": check_lstm,
    "TCNRegressor": check_tcn,
}


def main() -> int:
    for name, check in CHECKS.items():
        mod = load_like_freqai(name)
        check_windows(mod, name)
        check(mod, name)
        print()
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
