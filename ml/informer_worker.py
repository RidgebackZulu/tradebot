"""Informer (AAAI'21) worker subprocess for Bitcoin price prediction.

ProbSparse self-attention transformer for long-sequence time-series forecasting.

Reads JSON from stdin: {"prices": [[timestamp_ms, price], ...]}
Writes JSON to stdout: {"score": float, "details": {...}}
"""

import sys
import json
import numpy as np

import torch
import torch.nn as nn

import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.models.informer_model import Informer


SEQ_LENGTH = 96  # 8 hours of 5-min data


def get_device():
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    try:
        input_data = json.loads(sys.stdin.read())
        prices = input_data["prices"]

        if len(prices) < SEQ_LENGTH + 10:
            json.dump({"score": 0, "details": {"error": "insufficient data"}}, sys.stdout)
            return

        device = get_device()

        values = np.array([p[1] for p in prices], dtype=np.float32)
        min_val, max_val = float(values.min()), float(values.max())
        if max_val == min_val:
            json.dump({"score": 0, "details": {"error": "no price variance"}}, sys.stdout)
            return

        normalized = (values - min_val) / (max_val - min_val)

        X, y = [], []
        for i in range(len(normalized) - SEQ_LENGTH):
            X.append(normalized[i : i + SEQ_LENGTH])
            y.append(normalized[i + SEQ_LENGTH])
        X = np.array(X)
        y = np.array(y)

        X_tensor = torch.FloatTensor(X).unsqueeze(-1).to(device)
        y_tensor = torch.FloatTensor(y).to(device)

        label_len = SEQ_LENGTH // 2

        model = Informer(
            enc_in=1, dec_in=1, c_out=1,
            seq_len=SEQ_LENGTH, label_len=label_len, pred_len=1,
            d_model=64, n_heads=4, e_layers=2, d_layers=1,
            d_ff=128, dropout=0.1,
        ).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.MSELoss()

        # Decoder input is the last label_len steps
        dec_input = X_tensor[:, -label_len:, :]

        model.train()
        final_loss = 0.0
        for epoch in range(30):
            optimizer.zero_grad()
            output = model(X_tensor, dec_input)
            loss = criterion(output.squeeze(), y_tensor)
            loss.backward()
            optimizer.step()
            final_loss = loss.item()

        model.eval()
        with torch.no_grad():
            last_x = torch.FloatTensor(X[-1:]).unsqueeze(-1).to(device)
            last_dec = last_x[:, -label_len:, :]
            prediction = model(last_x, last_dec).item()

        predicted_price = prediction * (max_val - min_val) + min_val
        current_price = prices[-1][1]
        pct_change = (predicted_price - current_price) / current_price * 100 if current_price else 0
        score = max(-100.0, min(100.0, pct_change * 50.0))

        json.dump({
            "score": round(score, 2),
            "details": {
                "predicted_price": round(predicted_price, 2),
                "current_price": round(current_price, 2),
                "predicted_change_pct": round(pct_change, 4),
                "training_loss": round(final_loss, 6),
                "device": str(device),
            },
        }, sys.stdout)

    except Exception as e:
        json.dump({"score": 0, "details": {"error": str(e)}}, sys.stdout)


if __name__ == "__main__":
    main()
