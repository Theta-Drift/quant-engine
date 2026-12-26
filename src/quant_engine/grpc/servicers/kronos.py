import pandas as pd

from quant_engine.grpc import quant_pb2, quant_pb2_grpc
from quant_engine.time_series import Kronos


class KronosServicer(quant_pb2_grpc.TimeSeriesServicer):
    def __init__(self, kronos: Kronos) -> None:
        self.kronos = kronos

    def Kronos(self, request, context):
        candles = pd.DataFrame({
            "timestamp": pd.to_datetime(pd.Series([c.timestamp for c in request.candles]), utc=True, format="ISO8601"),
            "open": [c.open for c in request.candles],
            "high": [c.high for c in request.candles],
            "low": [c.low for c in request.candles],
            "close": [c.close for c in request.candles],
            "volume": [c.volume for c in request.candles],
        })
        forecast = self.kronos.predict(request.ticker, candles)

        return quant_pb2.KronosResponse(
            steps=[
                quant_pb2.KronosStep(timestamp=timestamp.isoformat(), low=low, median=median, high=high)
                for timestamp, low, median, high in zip(
                    forecast.timestamps, forecast.low, forecast.median, forecast.high,
                )
            ],
            volatility=forecast.volatility,
        )
