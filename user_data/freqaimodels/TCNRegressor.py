"""
Temporal Convolutional Network with a quantile head, for FreqAI.

Self-contained: drop this file into `user_data/freqaimodels/` and select it with
`--freqaimodel TCNRegressor`. Nothing is copied into the `freqtrade` package.

Why a TCN instead of another recurrent model
--------------------------------------------
Dilated *causal* convolutions grow the receptive field exponentially with depth
(`1 + 2(k-1)(2^L - 1)`, two convs per block) while training in parallel, so a
5-level stack at kernel 3 sees 125 candles at a fraction of an LSTM's parameter
count and without its sequential-optimisation instability.

Why quantiles instead of a point estimate
-----------------------------------------
Crypto returns are heteroskedastic: the same predicted magnitude means very
different things in calm and stressed regimes. This model predicts the 0.1 / 0.5
/ 0.9 quantiles, giving the strategy a confidence width to filter or size on.

The quantiles are ordered *by construction* rather than hoped for:

    q_med  = base
    q_low  = base - softplus(a)
    q_high = base + softplus(b)

so `q_low <= q_med <= q_high` always holds, and a crossing cannot corrupt
downstream threshold logic.

Target layout
-------------
FreqAI derives `dk.label_list` from every column containing `&`, in dataframe
order. The strategy therefore emits three target columns that all hold the same
realised forward return:

    &-s_down   &-s_target   &-s_up

Each head is trained with the pinball loss at 0.1 / 0.5 / 0.9 respectively. The
labels are identical on purpose: they are three views of one series, not three
different quantities.
"""

from __future__ import annotations

import logging
import os
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from pandas import DataFrame
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from freqtrade.freqai.base_models.BasePyTorchRegressor import BasePyTorchRegressor
from freqtrade.freqai.data_kitchen import FreqaiDataKitchen
from freqtrade.freqai.torch.PyTorchDataConvertor import (
    DefaultPyTorchDataConvertor,
    PyTorchDataConvertor,
)
from freqtrade.freqai.torch.PyTorchTrainerInterface import PyTorchTrainerInterface

logger = logging.getLogger(__name__)

# Keep this module importable for pickle: FreqAI loads user models by absolute
# path and then removes the directory from sys.path.
_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
if _MODULE_DIR not in sys.path:
    sys.path.append(_MODULE_DIR)

QUANTILES = (0.1, 0.5, 0.9)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def make_windows(x: torch.Tensor, window: int) -> torch.Tensor:
    """(N, F) -> (N, window, F) with left padding, preserving row count."""
    if window <= 1:
        return x.unsqueeze(1)
    pad = x[:1].repeat(window - 1, 1)
    padded = torch.cat([pad, x], dim=0)
    return padded.unfold(0, window, 1).permute(0, 2, 1)


def seed_everything(seed: int) -> None:
    """Make a training run reproducible: weights init and batch shuffling."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pinball_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Quantile (pinball) loss.

    :param pred: (B, Q) predictions, one column per quantile
    :param target: (B,) realised values
    """
    errors = target.unsqueeze(1) - pred
    q = torch.tensor(QUANTILES, device=pred.device, dtype=pred.dtype).unsqueeze(0)
    return torch.maximum(q * errors, (q - 1.0) * errors).mean()


# ---------------------------------------------------------------------------
# network
# ---------------------------------------------------------------------------
class CausalConvBlock(nn.Module):
    """Two dilated causal convolutions with residual and channel-wise norm."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dilation: int,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.pad = dilation * (kernel_size - 1)
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, dilation=dilation)
        self.norm1 = nn.LayerNorm(out_channels)
        self.norm2 = nn.LayerNorm(out_channels)
        self.drop = nn.Dropout(dropout)
        self.skip = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def _causal(self, x: torch.Tensor, conv: nn.Conv1d, norm: nn.LayerNorm) -> torch.Tensor:
        # Left-pad only. Symmetric padding would leak future candles into the
        # past, which is the classic lookahead bug in TCN implementations.
        x = F.pad(x, (self.pad, 0))
        x = conv(x)
        x = norm(x.transpose(1, 2)).transpose(1, 2)
        x = F.gelu(x)
        return self.drop(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self._causal(x, self.conv1, self.norm1)
        y = self._causal(y, self.conv2, self.norm2)
        return y + self.skip(x)


class TCNNetwork(nn.Module):
    """Stack of causal conv blocks with an ordered quantile head."""

    def __init__(
        self,
        input_dim: int,
        num_channels: int = 32,
        num_levels: int = 5,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.num_channels = int(num_channels)
        self.num_levels = int(num_levels)
        self.kernel_size = int(kernel_size)
        self.dropout = float(dropout)

        channels = [self.num_channels * (2**i) for i in range(self.num_levels)]
        channels = [min(c, 256) for c in channels]

        self.input_proj = nn.Conv1d(self.input_dim, channels[0], 1)
        self.blocks = nn.ModuleList(
            CausalConvBlock(
                in_channels=channels[i - 1] if i else channels[0],
                out_channels=channels[i],
                dilation=2**i,
                kernel_size=self.kernel_size,
                dropout=self.dropout,
            )
            for i in range(self.num_levels)
        )
        self.head = nn.Linear(channels[-1], 3)  # base, offset_low, offset_high

    @property
    def receptive_field(self) -> int:
        # Two convolutions per block, dilations 1, 2, 4, ...:
        # 1 + 2*(k-1)*(2^L - 1). At k=3, L=5 this is 125, not 63;
        # window_size below that truncates the field.
        return 1 + 2 * (self.kernel_size - 1) * (2**self.num_levels - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, F) -> (B, 3) ordered as [q_low, q_med, q_high]."""
        if x.dim() == 2:
            x = x.unsqueeze(1)
        h = self.input_proj(x.transpose(1, 2))
        for block in self.blocks:
            h = block(h)
        h = h[:, :, -1]

        base, off_low, off_high = self.head(h).split(1, dim=1)
        # Softplus keeps the offsets strictly positive, so the quantiles can
        # never cross regardless of what the network learns.
        return torch.cat(
            [base - F.softplus(off_low), base, base + F.softplus(off_high)], dim=1
        )

    @property
    def arch(self) -> dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "num_channels": self.num_channels,
            "num_levels": self.num_levels,
            "kernel_size": self.kernel_size,
            "dropout": self.dropout,
        }


# ---------------------------------------------------------------------------
# trainer
# ---------------------------------------------------------------------------
class TCNTrainer(PyTorchTrainerInterface):
    """Quantile training loop and persistence for `TCNNetwork`."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: str,
        data_convertor: PyTorchDataConvertor,
        model_meta_data: dict[str, Any] | None = None,
        window_size: int = 1,
        tb_logger: Any = None,
        **kwargs: Any,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.device = str(device)
        self.data_convertor = data_convertor
        self.model_meta_data = model_meta_data or {}
        self.window_size = int(window_size)
        self.tb_logger = tb_logger
        self.n_epochs = int(kwargs.get("n_epochs", 30))
        self.batch_size = int(kwargs.get("batch_size", 64))
        self.test_batch_counter = 0

        # Hybrid component: a ridge model on the same features. The TCN's
        # sequence view and a linear view fail in different regimes, so the
        # blended median is more stable than either alone.
        self.blend_weight = float(kwargs.get("blend_weight", 0.5))
        self.ridge = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["tb_logger"] = None  # file writers are not picklable
        return state

    def _target(self, y: torch.Tensor) -> torch.Tensor:
        """Collapse the (identical) target columns to a single series."""
        y = y.float()
        return y[:, 0] if y.dim() == 2 else y

    def _loader(self, data_dictionary: dict[str, DataFrame], split: str) -> DataLoader | None:
        features_key, labels_key = f"{split}_features", f"{split}_labels"
        if features_key not in data_dictionary or labels_key not in data_dictionary:
            return None

        x = self.data_convertor.convert_x(data_dictionary[features_key], self.device)
        y = self._target(self.data_convertor.convert_y(data_dictionary[labels_key], self.device))
        x = make_windows(x, self.window_size)
        if len(x) == 0:
            return None

        n = len(x)
        batch_size = max(1, min(self.batch_size, n))
        return DataLoader(
            TensorDataset(x, y),
            batch_size=batch_size,
            shuffle=(split == "train"),
            drop_last=n > batch_size,
            num_workers=0,
        )

    def fit(self, data_dictionary: dict[str, DataFrame], splits: list[str]) -> None:
        train_loader = self._loader(data_dictionary, "train")
        if train_loader is None:
            raise ValueError("No training data available; cannot fit the model.")
        test_loader = self._loader(data_dictionary, "test") if "test" in splits else None

        scheduler = None
        if test_loader is not None:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-5
            )

        self.model.train()
        best_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None

        for epoch in range(self.n_epochs):
            running, batches = 0.0, 0
            for xb, yb in train_loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                loss = pinball_loss(self.model(xb), yb)

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

                running += loss.item()
                batches += 1

            train_loss = running / max(batches, 1)
            val_loss = self._estimate_loss(test_loader) if test_loader is not None else train_loss

            if val_loss < best_loss:
                best_loss = val_loss
                best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}

            if scheduler is not None:
                scheduler.step(val_loss)

            if epoch == 0 or (epoch + 1) % 5 == 0 or epoch == self.n_epochs - 1:
                logger.info(
                    "epoch %d/%d | train %.6f | val %.6f | lr %.2e",
                    epoch + 1,
                    self.n_epochs,
                    train_loss,
                    val_loss,
                    self.optimizer.param_groups[0]["lr"],
                )

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()

        if self.blend_weight < 1.0:
            self._fit_ridge(data_dictionary)

        logger.info("Training finished | best pinball loss %.6f", best_loss)

    def _fit_ridge(self, data_dictionary: dict[str, DataFrame]) -> None:
        """Fit the linear half of the hybrid on the same transformed targets."""
        try:
            X = np.asarray(data_dictionary["train_features"].values, dtype=np.float64)
            y = np.asarray(
                self._target(
                    self.data_convertor.convert_y(data_dictionary["train_labels"], "cpu")
                ).numpy(),
                dtype=np.float64,
            )
            mask = np.isfinite(y) & np.isfinite(X).all(axis=1)
            if mask.sum() < 50:
                logger.warning("Too few rows for the linear hybrid; using the TCN alone.")
                return
            self.ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(X[mask], y[mask])
            logger.info(
                "Ridge hybrid fitted on %d rows (blend weight %.2f)", mask.sum(), self.blend_weight
            )
        except Exception:
            logger.exception("Ridge hybrid failed; falling back to the TCN alone.")
            self.ridge = None

    @torch.no_grad()
    def _estimate_loss(self, loader: DataLoader) -> float:
        self.model.eval()
        total, batches = 0.0, 0
        for xb, yb in loader:
            loss = pinball_loss(self.model(xb.to(self.device)), yb.to(self.device))
            total += loss.item()
            batches += 1
            if self.tb_logger is not None:
                self.tb_logger.log_scalar("test_loss", loss.item(), self.test_batch_counter)
                self.test_batch_counter += 1
        self.model.train()
        return total / max(batches, 1)

    def save(self, path: Path) -> None:
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "model_meta_data": self.model_meta_data,
                "pytrainer": self,
            },
            path,
        )

    def load_from_checkpoint(self, checkpoint: dict) -> "TCNTrainer":
        self.model.load_state_dict(checkpoint["model_state_dict"])
        try:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        except (KeyError, ValueError):
            logger.warning("Optimizer state could not be restored; using a fresh optimizer.")
        self.model_meta_data = checkpoint.get("model_meta_data", self.model_meta_data)
        self.model.eval()
        return self


# ---------------------------------------------------------------------------
# FreqAI model
# ---------------------------------------------------------------------------
class TCNRegressor(BasePyTorchRegressor):
    """Quantile TCN regressor. Expects exactly three `&` target columns."""

    @property
    def data_convertor(self) -> PyTorchDataConvertor:
        return DefaultPyTorchDataConvertor(target_tensor_type=torch.float32)

    def _params(self) -> dict[str, Any]:
        model_kwargs = dict(self.freqai_info.get("model_kwargs", {}))
        training = dict(self.freqai_info.get("model_training_parameters", {}))
        nested = training.get("model_kwargs")
        if isinstance(nested, dict):
            model_kwargs = {**nested, **model_kwargs}
        return {
            "window_size": int(model_kwargs.get("window_size", 64)),
            "num_channels": int(model_kwargs.get("num_channels", 32)),
            "num_levels": int(model_kwargs.get("num_levels", 5)),
            "kernel_size": int(model_kwargs.get("kernel_size", 3)),
            "dropout": float(model_kwargs.get("dropout_percent", 0.1)),
            "learning_rate": float(training.get("learning_rate", 5e-4)),
            "weight_decay": float(training.get("weight_decay", 5e-5)),
            "n_epochs": int(training.get("n_epochs", 30)),
            "batch_size": int(
                training.get("trainer_kwargs", {}).get("batch_size", training.get("batch_size", 64))
            ),
            "random_seed": model_kwargs.get("random_seed"),
            "blend_weight": (
                float(model_kwargs.get("blend_weight", 0.5))
                if model_kwargs.get("hybrid_linear", False)
                else 1.0
            ),
        }

    def fit(self, data_dictionary: dict[str, Any], dk: FreqaiDataKitchen, **kwargs: Any) -> Any:
        if len(dk.label_list) != len(QUANTILES):
            raise ValueError(
                f"TCNRegressor expects {len(QUANTILES)} target columns "
                f"(one per quantile), found {len(dk.label_list)}: {dk.label_list}",
            )

        p = self._params()
        if p["random_seed"] is not None:
            seed_everything(int(p["random_seed"]))
        n_features = int(data_dictionary["train_features"].shape[1])

        model = TCNNetwork(
            input_dim=n_features,
            num_channels=p["num_channels"],
            num_levels=p["num_levels"],
            kernel_size=p["kernel_size"],
            dropout=p["dropout"],
        ).to(self.device)
        logger.info("TCN receptive field: %d candles", model.receptive_field)

        trainer = TCNTrainer(
            model=model,
            optimizer=torch.optim.AdamW(
                model.parameters(), lr=p["learning_rate"], weight_decay=p["weight_decay"]
            ),
            device=self.device,
            data_convertor=self.data_convertor,
            model_meta_data={"arch": model.arch, "window_size": p["window_size"]},
            window_size=p["window_size"],
            tb_logger=getattr(self, "tb_logger", None),
            n_epochs=p["n_epochs"],
            batch_size=p["batch_size"],
            blend_weight=p["blend_weight"],
        )
        trainer.fit(data_dictionary, self.splits)
        return trainer

    def predict(
        self, unfiltered_df: DataFrame, dk: FreqaiDataKitchen, **kwargs: Any
    ) -> tuple[DataFrame, np.ndarray]:
        dk.find_features(unfiltered_df)
        filtered_df, _ = dk.filter_features(
            unfiltered_df, dk.training_features_list, training_filter=False
        )
        dk.data_dictionary["prediction_features"] = filtered_df

        dk.data_dictionary["prediction_features"], outliers, _ = dk.feature_pipeline.transform(
            dk.data_dictionary["prediction_features"], outlier_check=True
        )

        features = dk.data_dictionary["prediction_features"]
        if len(features) == 0:
            return DataFrame(columns=dk.label_list), np.zeros(0, dtype=np.int_)

        x = self.data_convertor.convert_x(features, self.device)
        x = make_windows(x, self.model.window_size).to(self.device)

        self.model.model.eval()
        batch_size = max(1, int(getattr(self.model, "batch_size", 256)) * 4)
        chunks = []
        with torch.no_grad():
            for start in range(0, len(x), batch_size):
                chunks.append(self.model.model(x[start : start + batch_size]).detach().cpu())
        preds = torch.cat(chunks)

        # Blend the median with the linear view. Both live in the label
        # pipeline's transformed space, so they are directly comparable; the
        # result is clipped into the quantile band to preserve ordering.
        if getattr(self.model, "ridge", None) is not None:
            weight = float(getattr(self.model, "blend_weight", 0.5))
            linear = self.model.ridge.predict(np.asarray(features.values, dtype=np.float64))
            median = preds[:, 1].numpy()
            blended = np.clip(
                weight * median + (1.0 - weight) * linear,
                preds[:, 0].numpy(),
                preds[:, 2].numpy(),
            )
            preds[:, 1] = torch.tensor(blended, dtype=preds.dtype)

        # Column order must match dk.label_list order.
        pred_df = DataFrame(preds.numpy(), columns=dk.label_list)
        pred_df, _, _ = dk.label_pipeline.inverse_transform(pred_df)

        if dk.feature_pipeline["di"]:
            dk.DI_values = dk.feature_pipeline["di"].di_values
        else:
            dk.DI_values = np.zeros(outliers.shape[0])

        dk.do_predict = outliers
        return pred_df, dk.do_predict


# ---------------------------------------------------------------------------
# pickling support
# ---------------------------------------------------------------------------
# See LSTMRegressor.py for the full explanation: FreqAI executes this file with
# importlib and never registers it in sys.modules, so pickle's identity check
# fails without this registration.
if __name__ not in sys.modules:
    _module = types.ModuleType(__name__)
    _module.__dict__.update(globals())
    sys.modules[__name__] = _module
