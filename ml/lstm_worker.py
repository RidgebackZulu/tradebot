"""LSTM worker subprocess for Bitcoin price prediction.

Reads JSON from stdin: {"prices": [[timestamp_ms, price], ...]}
Writes JSON to stdout: {"score": float, "details": {...}}

Optimized for Apple M2 Silicon via MPS backend.
"""

import sys
import json
import numpy as np

import torch
import torch.nn as nn

# Add project root to path for imports
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.models.lstm_model import BitcoinLSTM


SEQ_LENGTH = 48  # 4 hours of 5-min data


def get_device():
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def prepare_sequences(prices):
    values = np.array([p[1] for p in prices], dtype=np.float32)
    min_val, max_val = float(values.min()), float(values.max())
    if max_val == min_val:
        return None, None, min_val, max_val
    normalized = (values - min_val) / (max_val - min_val)

    X, y = [], []
    for i in range(len(normalized) - SEQ_LENGTH):
        X.append(normalized[i : i + SEQ_LENGTH])
        y.append(normalized[i + SEQ_LENGTH])

    return np.array(X), np.array(y), min_val, max_val


def price_to_score(predicted, current):
    if current == 0:
        return 0.0
    pct = (predicted - current) / current * 100.0
    return max(-100.0, min(100.0, pct * 50.0))


def main():
    try:
        input_data = json.loads(sys.stdin.read())
        prices = input_data["prices"]

        if len(prices) < SEQ_LENGTH + 10:
            json.dump({"score": 0, "details": {"error": "insufficient data"}}, sys.stdout)
            return

        device = get_device()
        X, y, min_val, max_val = prepare_sequences(prices)
        if X is None:
            json.dump({"score": 0, "details": {"error": "no price variance"}}, sys.stdout)
            return

        X_tensor = torch.FloatTensor(X).unsqueeze(-1).to(device)
        y_tensor = torch.FloatTensor(y).to(device)

        model = BitcoinLSTM(input_size=1, hidden_size=64, num_layers=2).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.MSELoss()

        # Quick training
        model.train()
        final_loss = 0.0
        for epoch in range(50):
            optimizer.zero_grad()
            output = model(X_tensor)
            loss = criterion(output.squeeze(), y_tensor)
            loss.backward()
            optimizer.step()
            final_loss = loss.item()

        # Predict
        model.eval()
        with torch.no_grad():
            last_seq = torch.FloatTensor(X[-1:]).unsqueeze(-1).to(device)
            prediction = model(last_seq).item()

        predicted_price = prediction * (max_val - min_val) + min_val
        current_price = prices[-1][1]
        score = price_to_score(predicted_price, current_price)

        json.dump({
            "score": round(score, 2),
            "details": {
                "predicted_price": round(predicted_price, 2),
                "current_price": round(current_price, 2),
                "predicted_change_pct": round(
                    (predicted_price - current_price) / current_price * 100, 4
                ) if current_price else 0,
                "training_loss": round(final_loss, 6),
                "device": str(device),
            },
        }, sys.stdout)

    except Exception as e:
        json.dump({"score": 0, "details": {"error": str(e)}}, sys.stdout)


if __name__ == "__main__":
    main()
