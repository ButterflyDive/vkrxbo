# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""GRU trained by quantile regression on the next-day return distribution."""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from collections.abc import Sequence
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from joblib import dump, load
from keras import Model, layers
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.optimizers import AdamW
from sklearn.preprocessing import StandardScaler

from ml.features import FEATURE_COLUMNS, build_features

SEED = 42
keras.utils.set_random_seed(SEED)

DEFAULT_LEVELS: tuple[float, ...] = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.10,
    0.25,
    0.50,
    0.75,
    0.90,
    0.95,
    0.975,
    0.99,
    0.995,
)

VAL_FRACTION = 0.15  # Eval dataset proportion


@keras.saving.register_keras_serializable(package="nasdaq_bdf")
class PinballLoss(keras.losses.Loss):
    """Mean pinball (quantile) loss across the requested levels."""

    def __init__(self, levels: Sequence[float], name: str = "pinball", **kwargs):
        super().__init__(name=name, **kwargs)
        self.levels = [float(x) for x in levels]

    def call(self, y_true, y_pred):
        """Pinball loss of each sample, averaged over the levels."""
        taus = tf.constant(np.asarray(self.levels, dtype="float32").reshape(1, -1))
        taus = tf.cast(taus, y_pred.dtype)
        error = tf.cast(y_true, y_pred.dtype) - y_pred
        return tf.reduce_mean(tf.maximum(taus * error, (taus - 1.0) * error), axis=-1)

    def get_config(self):
        """Serialisable config, so a saved model can be reloaded."""
        return {**super().get_config(), "levels": self.levels}


@keras.saving.register_keras_serializable(package="nasdaq_bdf")
class MonotoneQuantileHead(layers.Layer):
    """Outputs non-crossing quantiles by construction."""

    def __init__(self, levels: Sequence[float], **kwargs):
        super().__init__(**kwargs)
        self.levels = [float(x) for x in levels]
        self.median_idx = int(np.argmin(np.abs(np.asarray(self.levels) - 0.5)))
        self.n_below = self.median_idx
        self.n_above = len(self.levels) - self.median_idx - 1
        self.median_layer = layers.Dense(1, name="median")
        self.below_layer = layers.Dense(self.n_below, activation="softplus", name="gaps_below")
        self.above_layer = layers.Dense(self.n_above, activation="softplus", name="gaps_above")

    def build(self, input_shape):
        """Create the weights of the three child layers."""
        self.median_layer.build(input_shape)
        self.below_layer.build(input_shape)
        self.above_layer.build(input_shape)
        super().build(input_shape)

    def call(self, x):
        """Median plus cumulated positive gaps below and above it."""
        median = self.median_layer(x)
        eps = 1e-4  # keeps every gap strictly positive
        below = tf.cumsum(self.below_layer(x) + eps, axis=1, reverse=True)
        above = tf.cumsum(self.above_layer(x) + eps, axis=1)
        return tf.concat([median - below, median, median + above], axis=1)

    def compute_output_shape(self, input_shape):
        """One output per quantile level."""
        return (input_shape[0], len(self.levels))

    def get_config(self):
        """Serialisable config, so a saved model can be reloaded."""
        return {**super().get_config(), "levels": self.levels}


class QuantileGRU:
    """Sequence model over risk features, trained with the pinball loss."""

    def __init__(
        self,
        model_dir: str | Path = "models",
        window: int = 60,
        levels: Sequence[float] = DEFAULT_LEVELS,
        train_fraction: float = 0.7,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.window = window
        self.levels = tuple(levels)
        self.train_fraction = train_fraction
        self.model: Model | None = None
        self.scaler = StandardScaler()

    @property
    def columns(self) -> list[str]:
        """Output column names, one per quantile level (q0.01, q0.05...)."""
        return [f"q{level:g}" for level in self.levels]

    # DATA
    def make_sequences(self, prices: pd.DataFrame, fit_scaler: bool = True):
        """Build (X, y, target_dates, split)."""
        feats = build_features(prices)
        values = feats[FEATURE_COLUMNS].to_numpy(dtype="float64")
        target = feats["ret_next"].to_numpy(dtype="float64")
        target_dates = pd.DatetimeIndex(feats["next_date"])

        n_samples = len(values) - self.window + 1
        if n_samples <= 1:
            raise ValueError(
                f"Not enough history: {len(values)} usable rows for window={self.window}."
            )
        split = max(1, int(n_samples * self.train_fraction))

        if fit_scaler:
            self.scaler.fit(values[: split - 1 + self.window])
        scaled = self.scaler.transform(values)

        X = np.stack(
            [scaled[i - self.window : i] for i in range(self.window, self.window + n_samples)]
        )
        lo = self.window - 1
        y = target[lo : lo + n_samples].reshape(-1, 1)
        return X, y, target_dates[lo : lo + n_samples], split

    # MODEL
    def build(self, input_shape) -> Model:
        """Two stacked GRUs feeding the monotone quantile head, compiled with the pinball loss."""
        inp = layers.Input(shape=input_shape)
        x = layers.GRU(64, return_sequences=True)(inp)
        x = layers.Dropout(0.2)(x)
        x = layers.LayerNormalization()(x)
        x = layers.GRU(32)(x)
        x = layers.Dropout(0.2)(x)
        x = layers.LayerNormalization()(x)
        x = layers.Dense(32, activation="relu")(x)
        out = MonotoneQuantileHead(self.levels)(x)

        model = Model(inp, out)
        model.compile(
            optimizer=AdamW(learning_rate=1e-3, weight_decay=1e-4, clipnorm=1.0),
            loss=PinballLoss(self.levels),
        )
        return model

    def train(
        self,
        prices: pd.DataFrame,
        ticker: str,
        epochs: int = 80,
        batch_size: int = 64,
        verbose: int = 0,
    ) -> dict:
        """Train on the first part of the history, save the model, return a summary."""
        X, y, dates, split = self.make_sequences(prices, fit_scaler=True)
        val_cut = int(split * (1 - VAL_FRACTION))
        X_tr, y_tr = X[:val_cut], y[:val_cut]
        X_es, y_es = X[val_cut:split], y[val_cut:split]
        X_ev = X[split:]
        if min(len(X_tr), len(X_es), len(X_ev)) == 0:
            raise ValueError(
                "Train, early-stopping or evaluation split is empty, provide a longer history."
            )

        self.model = self.build((X.shape[1], X.shape[2]))
        history = self.model.fit(
            X_tr,
            y_tr,
            validation_data=(X_es, y_es),
            epochs=epochs,
            batch_size=batch_size,
            shuffle=False,  # time series
            verbose=verbose,
            callbacks=[
                EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
                ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5),
            ],
        )
        self.save(ticker)
        return {
            "epochs_run": len(history.history["loss"]),
            "val_pinball": float(min(history.history["val_loss"])),
            "n_train": int(len(X_tr)),
            "n_early_stop": int(len(X_es)),
            "n_eval": int(len(X_ev)),
            "eval_start": str(pd.Timestamp(dates[split]).date()),
        }

    # FORECAST
    def predict_quantiles(self, prices: pd.DataFrame) -> pd.DataFrame:
        """One-day-ahead quantiles, indexed by the date they apply to."""
        if self.model is None:
            raise RuntimeError("No model, call train() or load() first.")
        X, y, dates, split = self.make_sequences(prices, fit_scaler=False)
        preds = self.model.predict(X, verbose=0)
        out = pd.DataFrame(preds, index=dates, columns=self.columns)
        out["realised"] = y.ravel()
        out["is_eval"] = np.arange(len(out)) >= split
        return out

    # PERSISTENCE
    def save(self, ticker: str) -> None:
        """Save the network, the scaler and the geometry to `<ticker>_qgru.joblib`."""
        dump(
            {
                "model": self.model,
                "scaler": self.scaler,
                "window": self.window,
                "levels": list(self.levels),
                "train_fraction": self.train_fraction,
            },
            self.model_dir / f"{ticker}_qgru.joblib",
        )

    def load(self, ticker: str) -> None:
        """Load what `save` wrote."""
        obj = load(self.model_dir / f"{ticker}_qgru.joblib")
        self.model = obj["model"]
        self.scaler = obj["scaler"]
        self.window = obj["window"]
        self.levels = tuple(obj["levels"])
        self.train_fraction = obj.get("train_fraction", self.train_fraction)
