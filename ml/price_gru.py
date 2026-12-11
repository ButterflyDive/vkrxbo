# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Part 2: the experiment that failed, kept runnable."""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from pathlib import Path

import keras
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
from joblib import dump, load
from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from keras.layers import GRU, Dense, Dropout, Input, LayerNormalization
from keras.losses import Huber
from keras.models import Model
from keras.optimizers import AdamW
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import MinMaxScaler

from utils.const import ColumnNames
from utils.utils import ensure_datetime_index

SEED = 42
keras.utils.set_random_seed(SEED)

TRAIN_FRACTION = 0.8
# Share of the training part kept aside for early stopping.
VAL_FRACTION = 0.15


class PriceGRU:
    """Multi-horizon GRU on log-returns, with a leakage-free chronological split."""

    NUMERIC_FEATURES = [
        ColumnNames.OPEN.value,
        ColumnNames.HIGH.value,
        ColumnNames.LOW.value,
        ColumnNames.CLOSE.value,
        ColumnNames.VOLUME.value,
        ColumnNames.SMA_20.value,
        ColumnNames.EMA_20.value,
        ColumnNames.BOLLINGER_UPPER.value,
        ColumnNames.BOLLINGER_LOWER.value,
        ColumnNames.RSI_14.value,
        ColumnNames.MACD.value,
        ColumnNames.RETURN.value,
        ColumnNames.VOLATILITY.value,
    ]
    CALENDAR_FEATURES = ["day_sin", "day_cos", "month_sin", "month_cos"]

    def __init__(self, model_dir: str, window: int = 60, horizon: int = 5) -> None:
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.window = window
        self.horizon = horizon
        self.model = None
        self.scaler = MinMaxScaler()
        self.market = mcal.get_calendar("NYSE")

    @property
    def features(self) -> list:
        """Input columns, in the order the scaler and the network expect them."""
        return self.NUMERIC_FEATURES + self.CALENDAR_FEATURES

    # INDICATORS
    @staticmethod
    def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """Technical indicators plus the stationary log-return target."""
        df = ensure_datetime_index(df)
        close = df[ColumnNames.CLOSE.value].astype(float)
        if (close <= 0).any():
            raise ValueError("Close prices must be strictly positive to take log-returns.")

        df[ColumnNames.SMA_20.value] = close.rolling(20, min_periods=1).mean()
        df[ColumnNames.EMA_20.value] = close.ewm(span=20, adjust=False).mean()
        std = close.rolling(20, min_periods=1).std()
        df[ColumnNames.BOLLINGER_UPPER.value] = df[ColumnNames.SMA_20.value] + 2 * std
        df[ColumnNames.BOLLINGER_LOWER.value] = df[ColumnNames.SMA_20.value] - 2 * std

        delta = close.diff()
        gain = delta.clip(lower=0).rolling(14, min_periods=1).mean()
        loss = (-delta.clip(upper=0)).rolling(14, min_periods=1).mean()
        df[ColumnNames.RSI_14.value] = 100 - (100 / (1 + gain / (loss + 1e-9)))

        df[ColumnNames.MACD.value] = (
            close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
        )
        df[ColumnNames.RETURN.value] = close.pct_change().fillna(0.0)
        df[ColumnNames.VOLATILITY.value] = (
            df[ColumnNames.RETURN.value].rolling(10, min_periods=1).std().fillna(0.0)
        )

        df["log_close"] = np.log(close)
        df["y"] = df["log_close"].diff().fillna(0.0)

        dow, month = df.index.dayofweek, df.index.month
        df["day_sin"], df["day_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
        df["month_sin"], df["month_cos"] = (
            np.sin(2 * np.pi * month / 12),
            np.cos(2 * np.pi * month / 12),
        )
        return df.bfill().ffill()

    # DATA PREP
    def _featurize(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self.add_indicators(df)
        df[ColumnNames.VOLUME.value] = np.log1p(df[ColumnNames.VOLUME.value].astype(float))
        return df

    def prepare(
        self, df: pd.DataFrame, fit_scaler: bool = True
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Build (X, Y, split), chronological, with a leakage-free scaling."""
        df = self._featurize(df)
        values = df[self.features].to_numpy(dtype="float64")
        y_full = df["y"].to_numpy(dtype="float64")

        n_samples = len(values) - self.window - self.horizon + 1
        if n_samples <= 1:
            raise ValueError(
                f"Not enough history: {len(values)} rows for window={self.window} "
                f"and horizon={self.horizon}."
            )
        split = max(1, int(n_samples * TRAIN_FRACTION))

        if fit_scaler:
            self.scaler.fit(values[: split - 1 + self.window])
        scaled = self.scaler.transform(values)

        X = np.stack(
            [scaled[i - self.window : i] for i in range(self.window, self.window + n_samples)]
        )
        Y = np.stack(
            [y_full[i : i + self.horizon] for i in range(self.window, self.window + n_samples)]
        )
        return X, Y, split

    # MODEL
    def build(self, input_shape: tuple[int, int], output_dim: int) -> Model:
        """Two stacked GRUs and a dense head that outputs `output_dim` log-returns."""
        inp = Input(shape=input_shape)
        x = GRU(128, return_sequences=True)(inp)
        x = Dropout(0.2)(x)
        x = LayerNormalization()(x)
        x = GRU(64)(x)
        x = Dropout(0.2)(x)
        x = LayerNormalization()(x)
        x = Dense(64, activation="relu")(x)
        x = Dropout(0.2)(x)
        model = Model(inp, Dense(output_dim)(x))
        model.compile(
            optimizer=AdamW(learning_rate=3e-4, weight_decay=1e-4, clipnorm=1.0),
            loss=Huber(),
            metrics=["mae", "mse"],
        )
        return model

    # METRICS
    @staticmethod
    def _price_metrics(true_prices: np.ndarray, pred_prices: np.ndarray) -> dict[str, float]:
        return {
            "mae": float(mean_absolute_error(true_prices, pred_prices)),
            "rmse": float(root_mean_squared_error(true_prices, pred_prices)),
            "mape": float(np.mean(np.abs((true_prices - pred_prices) / true_prices)) * 100),
        }

    def _rebuild_prices(self, log_close: np.ndarray, split: int, returns: np.ndarray) -> np.ndarray:
        out = []
        for k in range(returns.shape[0]):
            base = split + k + self.window - 1
            if base >= len(log_close):
                break
            out.append(np.exp(log_close[base] + np.cumsum(returns[k])))
        return np.concatenate(out) if out else np.array([])

    # TRAIN
    def train(
        self,
        df: pd.DataFrame,
        ticker: str,
        epochs: int = 60,
        batch_size: int = 64,
        verbose: int = 1,
    ) -> dict:
        """Train, then report the model AND the random walk side by side."""
        X, Y, split = self.prepare(df, fit_scaler=True)
        val_cut = int(split * (1 - VAL_FRACTION))
        X_train, Y_train = X[:val_cut], Y[:val_cut]
        X_es, Y_es = X[val_cut:split], Y[val_cut:split]
        X_val, Y_val = X[split:], Y[split:]
        if min(len(X_train), len(X_es), len(X_val)) == 0:
            raise ValueError(
                "Train, early-stopping or test split is empty, provide a longer history."
            )

        self.model = self.build((X.shape[1], X.shape[2]), output_dim=self.horizon)
        ckpt = self.model_dir / f"{ticker}_temp.keras"
        self.model.fit(
            X_train,
            Y_train,
            validation_data=(X_es, Y_es),
            epochs=epochs,
            batch_size=batch_size,
            shuffle=False,  # time series
            verbose=verbose,
            callbacks=[
                EarlyStopping(
                    monitor="val_loss", patience=8, min_delta=1e-4, restore_best_weights=True
                ),
                ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5),
                ModelCheckpoint(filepath=str(ckpt), monitor="val_loss", save_best_only=True),
            ],
        )

        Y_pred = self.model.predict(X_val, verbose=0)
        log_close = np.log(self._featurize(df)[ColumnNames.CLOSE.value].to_numpy(dtype="float64"))

        true_prices = self._rebuild_prices(log_close, split, Y_val)
        pred_prices = self._rebuild_prices(log_close, split, Y_pred)
        naive_prices = self._rebuild_prices(log_close, split, np.zeros_like(Y_val))

        metrics = self._price_metrics(true_prices, pred_prices)
        baseline = self._price_metrics(true_prices, naive_prices)
        up = Y_val[:, 0] > 0

        metrics.update(
            hit_rate=float(np.mean(np.sign(Y_val[:, 0]) == np.sign(Y_pred[:, 0]))),
            baseline_mae=baseline["mae"],
            baseline_rmse=baseline["rmse"],
            baseline_mape=baseline["mape"],
            baseline_hit_rate=float(max(up.mean(), 1 - up.mean())),
            return_correlation=float(np.corrcoef(Y_val[:, 0], Y_pred[:, 0])[0, 1]),
            n_val_samples=int(len(X_val)),
        )

        self.save_full(ticker)
        ckpt.unlink(missing_ok=True)
        return metrics

    def save_full(self, ticker: str) -> None:
        """Save the network, the scaler and the geometry to `<ticker>_price_gru.joblib`."""
        dump(
            {
                "model": self.model,
                "scaler": self.scaler,
                "window": self.window,
                "horizon": self.horizon,
                "features": self.features,
            },
            self.model_dir / f"{ticker}_price_gru.joblib",
        )

    def load_full(self, ticker: str) -> None:
        """Load what `save_full` wrote."""
        obj = load(self.model_dir / f"{ticker}_price_gru.joblib")
        self.model, self.scaler = obj["model"], obj["scaler"]
        self.window = obj.get("window", self.window)
        self.horizon = obj.get("horizon", self.model.output_shape[-1])

    def replay(self, df: pd.DataFrame) -> pd.DataFrame:
        """Blind forecasts over the held-out tail, no retraining."""
        if self.model is None:
            raise RuntimeError("No model loaded, call train() or load_full() first.")
        X, _, split = self.prepare(df, fit_scaler=False)
        if split >= len(X):
            raise ValueError("Not enough history left to hold out a test period.")

        starts = np.arange(split, len(X), self.horizon)
        pred = np.asarray(self.model.predict(X[starts], verbose=0))
        close = self._featurize(df)[ColumnNames.CLOSE.value].to_numpy(dtype="float64")
        dates = ensure_datetime_index(df).index

        paths = []
        for p, (k, returns) in enumerate(zip(starts, pred, strict=True)):
            base = k + self.window - 1  # last observed session
            steps = base + np.arange(1, self.horizon + 1)
            paths.append(
                pd.DataFrame(
                    {
                        "Path": p,
                        "Origin": dates[base],
                        ColumnNames.DATE.value: dates[steps],
                        "Actual": close[steps],
                        "GRU": close[base] * np.exp(np.cumsum(returns)),
                        "Random walk": close[base],
                    }
                )
            )
        return pd.concat(paths, ignore_index=True)

    @staticmethod
    def mape(actual: np.ndarray, predicted: np.ndarray) -> float:
        """Mean absolute percentage error, in percent."""
        return float(np.mean(np.abs((actual - predicted) / actual)) * 100)

    # FORECAST
    def get_future_market_days(self, last_date: pd.Timestamp, days_ahead: int) -> pd.DatetimeIndex:
        """The next `days_ahead` NYSE sessions after `last_date`."""
        last_date = pd.Timestamp(last_date)
        if last_date.tz is not None:
            last_date = last_date.tz_localize(None)
        valid = self.market.valid_days(
            start_date=last_date + pd.Timedelta(days=1),
            end_date=last_date + pd.Timedelta(days=days_ahead * 4 + 10),
        )
        return pd.DatetimeIndex(valid.tz_localize(None))[:days_ahead]

    def predict_future(self, df: pd.DataFrame) -> pd.DataFrame:
        """Forecast the `horizon` sessions after the last row of `df` (Date, Prediction)."""
        if self.model is None:
            raise RuntimeError("No model loaded, call train() or load_full() first.")
        df = self._featurize(df)
        scaled = self.scaler.transform(df[self.features].to_numpy(dtype="float64"))
        X_input = scaled[-self.window :].reshape(1, self.window, scaled.shape[1])
        returns = np.asarray(self.model.predict(X_input, verbose=0)[0]).ravel()
        prices = np.exp(np.log(float(df[ColumnNames.CLOSE.value].iloc[-1])) + np.cumsum(returns))
        dates = self.get_future_market_days(df.index[-1], len(prices))
        n = min(len(dates), len(prices))
        return pd.DataFrame({"Date": dates[:n], "Prediction": prices[:n]})
