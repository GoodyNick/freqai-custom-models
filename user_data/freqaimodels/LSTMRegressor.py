"""
LSTM regressor for FreqAI.

This file is fully self-contained: nothing outside `user_data/` is modified, and
no files are copied into the `freqtrade` package. Freqtrade loads it by name:

    freqtrade backtesting --freqaimodel LSTMRegressor ...

Layout of this module
---------------------
    make_windows()          window builder shared by training and inference
    LSTMNetwork             the torch.nn.Module
    LSTMNetworkTrainer      training loop + persistence (PyTorchTrainerInterface)
    LSTMRegressor           the FreqAI model (fit / predict)

Design notes
------------
* Windowed input without breaking alignment. FreqAI expects one prediction per
  row of the feature dataframe. `make_windows` left-pads the sequence so that
  output length always equals input length. Training and inference use the
  exact same function, so there is no train/serve skew.
* Persistence follows the upstream contract in `data_drawer.save_data` /
  `load_data`: `save()` pickles `{"pytrainer": trainer}`, and
  `load_from_checkpoint()` returns the trainer, not a bare nn.Module. This is
  why `predict()` reads the network through `self.model.model`.
* `fit()` returns a trainer object. Returning `None` makes FreqAI take its
  "training failed" branch and emit null predictions for the whole window.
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
from pandas import DataFrame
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

# FreqAI imports this file by absolute path and then removes its directory from
# sys.path. Pickled objects reference this module by name, so keep the directory
# importable or torch.load() cannot reconstruct LSTMNetwork / LSTMNetworkTrainer.
_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
if _MODULE_DIR not in sys.path:
    sys.path.append(_MODULE_DIR)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def make_windows(x: torch.Tensor, window: int) -> torch.Tensor:
    """
    Turn a 2-D feature matrix into overlapping sequences, preserving length.

    (N, F) -> (N, window, F). Row `i` observes rows `i-window+1 .. i`. The head
    of the series is padded by repeating row 0 so the output keeps N rows and
    stays aligned with the dataframe.
    """
    if window <= 1:
        return x.unsqueeze(1)
    pad = x[:1].repeat(window - 1, 1)
    padded = torch.cat([pad, x], dim=0)
    # (N + window - 1, F) -> (N, F, window) -> (N, window, F)
    return padded.unfold(0, window, 1).permute(0, 2, 1)


def seed_everything(seed: int) -> None:
    """Make a training run reproducible: weights init and batch shuffling."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_loss(name: str) -> nn.Module:
    name = (name or "smooth_l1").lower()
    if name in {"mae", "l1"}:
        return nn.L1Loss()
    if name == "mse":
        return nn.MSELoss()
    if name in {"smooth_l1", "smoothl1", "huber"}:
        return nn.SmoothL1Loss()
    logger.warning("Unknown loss_function %r, falling back to SmoothL1Loss.", name)
    return nn.SmoothL1Loss()


def _as_target(y: torch.Tensor) -> torch.Tensor:
    """Collapse a label tensor to (N, 1) or (N,) without touching the batch dim."""
    if y.dim() == 2 and y.shape[1] == 1:
        return y.squeeze(-1)
    return y.reshape(-1)


# ---------------------------------------------------------------------------
# network
# ---------------------------------------------------------------------------
class LSTMNetwork(nn.Module):
    """Stacked LSTM with layer norm and a linear head."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)

        self.lstm = nn.LSTM(
            input_size=self.input_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout if self.num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(self.hidden_dim)
        self.head = nn.Linear(self.hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.head(self.norm(out))

    @property
    def arch(self) -> dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
        }


# ---------------------------------------------------------------------------
# trainer
# ---------------------------------------------------------------------------
class LSTMNetworkTrainer(PyTorchTrainerInterface):
    """
    Training loop and persistence for `LSTMNetwork`.

    Implements the three methods FreqAI relies on: `fit`, `save` and
    `load_from_checkpoint`.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        device: str,
        data_convertor: PyTorchDataConvertor,
        model_meta_data: dict[str, Any] | None = None,
        window_size: int = 1,
        tb_logger: Any = None,
        **kwargs: Any,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = str(device)
        self.data_convertor = data_convertor
        self.model_meta_data = model_meta_data or {}
        self.window_size = int(window_size)
        self.tb_logger = tb_logger

        self.n_epochs = int(kwargs.get("n_epochs", 30))
        self.batch_size = int(kwargs.get("batch_size", 64))
        self.test_batch_counter = 0

    # -- data ---------------------------------------------------------------
    def _loader(self, data_dictionary: dict[str, DataFrame], split: str) -> DataLoader | None:
        features_key = f"{split}_features"
        labels_key = f"{split}_labels"
        if features_key not in data_dictionary or labels_key not in data_dictionary:
            return None

        x = self.data_convertor.convert_x(data_dictionary[features_key], self.device)
        y = self.data_convertor.convert_y(data_dictionary[labels_key], self.device)
        x = make_windows(x, self.window_size)
        y = _as_target(y.float())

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

    # -- training -----------------------------------------------------------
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
            running = 0.0
            batches = 0
            for xb, yb in train_loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                pred = self.model(xb)
                loss = self.criterion(pred.squeeze(-1), yb)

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
                best_state = {
                    k: v.detach().clone() for k, v in self.model.state_dict().items()
                }

            if scheduler is not None:
                scheduler.step(val_loss)

            if epoch == 0 or (epoch + 1) % 5 == 0 or epoch == self.n_epochs - 1:
                lr = self.optimizer.param_groups[0]["lr"]
                logger.info(
                    "epoch %d/%d | train %.6f | val %.6f | lr %.2e",
                    epoch + 1,
                    self.n_epochs,
                    train_loss,
                    val_loss,
                    lr,
                )

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()
        logger.info("Training finished | best validation loss %.6f", best_loss)

    @torch.no_grad()
    def _estimate_loss(self, loader: DataLoader) -> float:
        self.model.eval()
        total = 0.0
        batches = 0
        for xb, yb in loader:
            xb = xb.to(self.device)
            yb = yb.to(self.device)
            loss = self.criterion(self.model(xb).squeeze(-1), yb)
            total += loss.item()
            batches += 1
            if self.tb_logger is not None:
                self.tb_logger.log_scalar("test_loss", loss.item(), self.test_batch_counter)
                self.test_batch_counter += 1
        self.model.train()
        return total / max(batches, 1)

    # -- persistence --------------------------------------------------------
    def __getstate__(self) -> dict[str, Any]:
        """Drop the TensorBoard logger: file writers are not picklable."""
        state = self.__dict__.copy()
        state["tb_logger"] = None
        return state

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

    def load_from_checkpoint(self, checkpoint: dict) -> "LSTMNetworkTrainer":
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
class LSTMRegressor(BasePyTorchRegressor):
    """FreqAI regressor backed by `LSTMNetwork`."""

    @property
    def data_convertor(self) -> PyTorchDataConvertor:
        return DefaultPyTorchDataConvertor(target_tensor_type=torch.float32)

    # -- config -------------------------------------------------------------
    def _params(self) -> dict[str, Any]:
        model_kwargs = dict(self.freqai_info.get("model_kwargs", {}))
        training = dict(self.freqai_info.get("model_training_parameters", {}))
        # older configs nested model_kwargs inside model_training_parameters
        nested = training.get("model_kwargs")
        if isinstance(nested, dict):
            model_kwargs = {**nested, **model_kwargs}
        return {
            "window_size": int(model_kwargs.get("window_size", 24)),
            "hidden_dim": int(model_kwargs.get("hidden_dim", 64)),
            "num_layers": int(model_kwargs.get("num_lstm_layers", 2)),
            "dropout": float(model_kwargs.get("dropout_percent", 0.2)),
            "learning_rate": float(training.get("learning_rate", 5e-4)),
            "weight_decay": float(training.get("weight_decay", 5e-5)),
            "n_epochs": int(training.get("n_epochs", 30)),
            "batch_size": int(training.get("trainer_kwargs", {}).get("batch_size", training.get("batch_size", 64))),
            "loss_function": str(training.get("loss_function", "smooth_l1")),
            "random_seed": model_kwargs.get("random_seed"),
        }

    # -- fit ----------------------------------------------------------------
    def fit(self, data_dictionary: dict[str, Any], dk: FreqaiDataKitchen, **kwargs: Any) -> Any:
        p = self._params()
        if p["random_seed"] is not None:
            seed_everything(int(p["random_seed"]))
        n_features = int(data_dictionary["train_features"].shape[1])

        model = LSTMNetwork(
            input_dim=n_features,
            hidden_dim=p["hidden_dim"],
            num_layers=p["num_layers"],
            dropout=p["dropout"],
        ).to(self.device)

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=p["learning_rate"], weight_decay=p["weight_decay"]
        )

        trainer = LSTMNetworkTrainer(
            model=model,
            optimizer=optimizer,
            criterion=build_loss(p["loss_function"]),
            device=self.device,
            data_convertor=self.data_convertor,
            model_meta_data={"arch": model.arch, "window_size": p["window_size"]},
            window_size=p["window_size"],
            tb_logger=getattr(self, "tb_logger", None),
            n_epochs=p["n_epochs"],
            batch_size=p["batch_size"],
        )

        logger.info(
            "Fitting LSTM | features=%d | window=%d | hidden=%d | layers=%d | epochs=%d",
            n_features,
            p["window_size"],
            p["hidden_dim"],
            p["num_layers"],
            p["n_epochs"],
        )
        trainer.fit(data_dictionary, self.splits)
        return trainer

    # -- predict ------------------------------------------------------------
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
            return DataFrame(columns=[dk.label_list[0]]), np.zeros(0, dtype=np.int_)

        x = self.data_convertor.convert_x(features, self.device)
        x = make_windows(x, self.model.window_size)
        x = x.to(self.device)

        self.model.model.eval()
        batch_size = max(1, int(getattr(self.model, "batch_size", 256)) * 4)
        chunks = []
        with torch.no_grad():
            for start in range(0, len(x), batch_size):
                chunks.append(self.model.model(x[start : start + batch_size]).detach().cpu())
        y = torch.cat(chunks).reshape(-1, 1)

        pred_df = DataFrame(y.numpy(), columns=[dk.label_list[0]])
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
# FreqAI executes this file with importlib.util.spec_from_file_location() and
# never registers it in sys.modules. Pickle identifies classes by
# "<module>.<name>" and re-imports the module to verify identity, so saving a
# trainer raises:
#
#   PicklingError: Can't pickle <class 'LSTMRegressor.LSTMNetworkTrainer'>:
#                  it's not the same object as LSTMRegressor.LSTMNetworkTrainer
#
# Registering this module under its own name makes the re-import resolve to the
# very same class objects. `__dict__.update` shares the objects, so identity holds.
if __name__ not in sys.modules:
    _module = types.ModuleType(__name__)
    _module.__dict__.update(globals())
    sys.modules[__name__] = _module
