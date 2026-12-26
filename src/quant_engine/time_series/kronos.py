import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .market_calendar import future_timestamps


@dataclass(frozen=True)
class KronosConfig:
    code_path: str = "models/kronos/code"
    model_id: str = "models/kronos/small"
    tokenizer_id: str = "models/kronos/tokenizer"
    max_context: int = 512
    samples: int = 30
    horizon: int = 2


@dataclass(frozen=True)
class KronosForecast:
    timestamps: list[pd.Timestamp]
    low: list[float]
    median: list[float]
    high: list[float]
    volatility: float


class Kronos:
    def __init__(self, config: KronosConfig | None = None) -> None:
        self.config = config or KronosConfig()

        sys.path.append(self.config.code_path)
        from model import Kronos as KronosModel, KronosPredictor, KronosTokenizer

        tokenizer = KronosTokenizer.from_pretrained(self.config.tokenizer_id).eval()
        model = KronosModel.from_pretrained(self.config.model_id).eval()
        self.predictor = KronosPredictor(model, tokenizer, max_context=self.config.max_context)

    def predict(self, ticker: str, candles: pd.DataFrame) -> KronosForecast:
        """Candles are oldest first, with timestamp, open, high, low, close and volume columns."""
        candles = candles.tail(self.config.max_context).reset_index(drop=True)
        past = candles["timestamp"]
        horizon = self.config.horizon
        future = future_timestamps(ticker, past, horizon)

        # Kronos averages sample_count internally; batching keeps every sampled path
        n = self.config.samples
        paths = self.predictor.predict_batch(
            [candles.drop(columns="timestamp")] * n, [past] * n, [future] * n,
            pred_len=horizon, sample_count=1, verbose=False,
        )

        closes = np.stack([path["close"].to_numpy() for path in paths])
        low, median, high = np.quantile(closes, [0.1, 0.5, 0.9], axis=0)
        returns = closes[:, -1] / candles["close"].iloc[-1] - 1

        return KronosForecast(
            timestamps=future.tolist(),
            low=low.tolist(),
            median=median.tolist(),
            high=high.tolist(),
            volatility=float(returns.std()),
        )
