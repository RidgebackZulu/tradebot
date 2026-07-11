"""NeuralProphet worker subprocess for Bitcoin price prediction.

Uses Facebook's NeuralProphet for time-series forecasting with
seasonality-aware neural network approach.

Reads JSON from stdin: {"prices": [[timestamp_ms, price], ...]}
Writes JSON to stdout: {"score": float, "details": {...}}
"""

import sys
import os
import io
import json
import warnings
import logging

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"


def main():
    # Read stdin before redirecting stdout
    input_raw = sys.stdin.read()

    # Redirect stdout to suppress NeuralProphet/tqdm training output
    real_stdout = sys.stdout
    sys.stdout = io.StringIO()

    try:
        import pandas as pd
        from neuralprophet import NeuralProphet, set_log_level
        set_log_level("ERROR")

        input_data = json.loads(input_raw)
        prices = input_data["prices"]

        if len(prices) < 100:
            sys.stdout = real_stdout
            json.dump({"score": 0, "details": {"error": "insufficient data"}}, real_stdout)
            return

        df = pd.DataFrame(prices, columns=["timestamp", "price"])
        df["ds"] = pd.to_datetime(df["timestamp"], unit="ms")
        df["y"] = df["price"]
        df = df[["ds", "y"]].copy()

        accelerator = "auto"
        try:
            import torch
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                accelerator = "mps"
        except ImportError:
            pass

        model = NeuralProphet(
            n_forecasts=3,
            n_lags=48,
            learning_rate=0.01,
            epochs=20,
            batch_size=32,
            accelerator=accelerator,
        )

        # Suppress tqdm by redirecting stderr too during fit
        old_stderr = sys.stderr
        sys.stderr = io.StringIO()
        try:
            model.fit(df, freq="5min")
        finally:
            sys.stderr = old_stderr

        future = model.make_future_dataframe(df, periods=3)
        forecast = model.predict(future)

        # yhat3 is the 3-step-ahead forecast (15 min out)
        predicted_price = float(forecast["yhat3"].dropna().iloc[-1])
        current_price = prices[-1][1]
        pct_change = (predicted_price - current_price) / current_price * 100 if current_price else 0
        score = max(-100.0, min(100.0, pct_change * 50.0))

        # Restore stdout and write result
        sys.stdout = real_stdout
        json.dump({
            "score": round(score, 2),
            "details": {
                "predicted_price": round(predicted_price, 2),
                "current_price": round(current_price, 2),
                "predicted_change_pct": round(pct_change, 4),
                "forecast_horizon": "15min",
                "accelerator": accelerator,
            },
        }, real_stdout)

    except Exception as e:
        sys.stdout = real_stdout
        json.dump({"score": 0, "details": {"error": str(e)}}, real_stdout)


if __name__ == "__main__":
    main()
