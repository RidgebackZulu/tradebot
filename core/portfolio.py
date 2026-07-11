import json
import os
import time
import threading
import config


class Portfolio:
    """Portfolio state: cash, satoshis, trade history with JSON persistence."""

    def __init__(self):
        self.cash = 0.0
        self.satoshis = 0
        self.initial_cash = 0.0
        self.trades = []
        self._lock = threading.Lock()

    def initialize(self, cash):
        with self._lock:
            self.cash = float(cash)
            self.initial_cash = float(cash)
            self.satoshis = 0
            self.trades = []
            self._persist()

    def buy(self, usd_spent, satoshis_bought, price):
        with self._lock:
            self.cash -= usd_spent
            self.satoshis += satoshis_bought
            self.trades.append({
                "action": "buy",
                "usd": round(usd_spent, 2),
                "satoshis": satoshis_bought,
                "price": round(price, 2),
                "timestamp": time.time(),
                "cash_after": round(self.cash, 2),
                "sats_after": self.satoshis,
            })
            self._persist()

    def sell(self, usd_received, satoshis_sold, price):
        with self._lock:
            self.cash += usd_received
            self.satoshis -= satoshis_sold
            self.trades.append({
                "action": "sell",
                "usd": round(usd_received, 2),
                "satoshis": satoshis_sold,
                "price": round(price, 2),
                "timestamp": time.time(),
                "cash_after": round(self.cash, 2),
                "sats_after": self.satoshis,
            })
            self._persist()

    def total_value(self, current_price):
        return self.cash + (self.satoshis / 1e8) * current_price

    def profit_loss(self, current_price):
        return self.total_value(current_price) - self.initial_cash

    def to_dict(self, current_price=None):
        d = {
            "cash": round(self.cash, 2),
            "satoshis": self.satoshis,
            "initial_cash": self.initial_cash,
            "trade_count": len(self.trades),
            "trades": self.trades[-50:],
        }
        if current_price is not None:
            d["total_value"] = round(self.total_value(current_price), 2)
            d["profit_loss"] = round(self.profit_loss(current_price), 2)
        return d

    def _persist(self):
        os.makedirs(os.path.dirname(config.PORTFOLIO_STATE_FILE), exist_ok=True)
        try:
            with open(config.PORTFOLIO_STATE_FILE, "w") as f:
                json.dump(self.to_dict(), f)
        except IOError:
            pass
