import numpy as np
import config


class TechnicalAnalysis:
    """RSI, EMA, MACD, Bollinger Bands, Volume analysis.

    Each indicator produces a sub-score from -100 to +100.
    Final = weighted average:
        RSI: 25%, EMA crossover: 25%, MACD: 25%, Bollinger: 15%, Volume: 10%
    """

    def analyze(self, prices):
        """prices: [[timestamp_ms, price], ...]  Returns score -100..+100."""
        closes = np.array([p[1] for p in prices], dtype=np.float64)
        if len(closes) < 30:
            return 0.0

        rsi = self._rsi_score(closes)
        ema = self._ema_score(closes)
        macd = self._macd_score(closes)
        bb = self._bollinger_score(closes)
        vol = self._volume_score(closes)

        score = rsi * 0.25 + ema * 0.25 + macd * 0.25 + bb * 0.15 + vol * 0.10
        return round(max(-100.0, min(100.0, score)), 2)

    def get_details(self, prices):
        """Return detailed breakdown for logging."""
        closes = np.array([p[1] for p in prices], dtype=np.float64)
        if len(closes) < 30:
            return {}
        return {
            "rsi_score": round(self._rsi_score(closes), 2),
            "ema_score": round(self._ema_score(closes), 2),
            "macd_score": round(self._macd_score(closes), 2),
            "bollinger_score": round(self._bollinger_score(closes), 2),
            "volume_score": round(self._volume_score(closes), 2),
            "rsi_value": round(self._rsi_value(closes), 2),
            "current_price": round(closes[-1], 2),
        }

    # --- RSI ---

    def _rsi_value(self, closes, period=None):
        period = period or config.RSI_PERIOD
        deltas = np.diff(closes)
        gains = np.where(deltas > 0, deltas, 0.0)
        losses = np.where(deltas < 0, -deltas, 0.0)

        if len(gains) < period:
            avg_gain = np.mean(gains) if len(gains) > 0 else 0
            avg_loss = np.mean(losses) if len(losses) > 0 else 0
        else:
            avg_gain = np.mean(gains[-period:])
            avg_loss = np.mean(losses[-period:])

        if avg_loss == 0:
            return 100.0
        rs = avg_gain / avg_loss
        return 100.0 - (100.0 / (1.0 + rs))

    def _rsi_score(self, closes):
        """RSI < 30 = oversold (bullish +), RSI > 70 = overbought (bearish -)."""
        rsi = self._rsi_value(closes)
        # Linear mapping: RSI 30 -> +100, RSI 50 -> 0, RSI 70 -> -100
        return max(-100.0, min(100.0, (50.0 - rsi) * 5.0))

    # --- EMA Crossover ---

    def _ema_score(self, closes):
        """EMA12 > EMA26 = bullish."""
        ema_short = self._compute_ema(closes, config.EMA_SHORT)
        ema_long = self._compute_ema(closes, config.EMA_LONG)
        if ema_long == 0:
            return 0.0
        diff_pct = (ema_short - ema_long) / ema_long * 100.0
        return max(-100.0, min(100.0, diff_pct * 200.0))

    # --- MACD ---

    def _macd_score(self, closes):
        """MACD histogram: positive = bullish."""
        ema12 = self._compute_ema(closes, 12)
        ema26 = self._compute_ema(closes, 26)
        macd_val = ema12 - ema26

        # Compute MACD for last N points to get signal line
        if len(closes) > 35:
            macd_series = []
            for i in range(max(26, len(closes) - 20), len(closes)):
                e12 = self._compute_ema(closes[:i + 1], 12)
                e26 = self._compute_ema(closes[:i + 1], 26)
                macd_series.append(e12 - e26)
            signal = self._compute_ema(np.array(macd_series), min(9, len(macd_series)))
        else:
            signal = macd_val

        histogram = macd_val - signal
        if closes[-1] == 0:
            return 0.0
        return max(-100.0, min(100.0, histogram / closes[-1] * 10000.0))

    # --- Bollinger Bands ---

    def _bollinger_score(self, closes):
        """Price near lower band = bullish, near upper = bearish."""
        period = min(config.BOLLINGER_PERIOD, len(closes))
        sma = np.mean(closes[-period:])
        std = np.std(closes[-period:])
        if std == 0:
            return 0.0

        upper = sma + config.BOLLINGER_STD * std
        lower = sma - config.BOLLINGER_STD * std
        price = closes[-1]

        if upper == lower:
            return 0.0
        position = (price - lower) / (upper - lower)
        return max(-100.0, min(100.0, (0.5 - position) * 200.0))

    # --- Volume Trend ---

    def _volume_score(self, closes):
        """Rising prices with momentum = bullish."""
        if len(closes) < 20:
            return 0.0
        recent = closes[-10:]
        older = closes[-20:-10]
        recent_mean = np.mean(recent)
        older_mean = np.mean(older)
        if older_mean == 0:
            return 0.0
        trend = (recent_mean - older_mean) / older_mean * 100.0
        return max(-100.0, min(100.0, trend * 50.0))

    # --- Helpers ---

    @staticmethod
    def _compute_ema(data, period):
        if len(data) == 0:
            return 0.0
        if len(data) < period:
            return float(np.mean(data))
        multiplier = 2.0 / (period + 1)
        ema = float(np.mean(data[:period]))
        for val in data[period:]:
            ema = (float(val) - ema) * multiplier + ema
        return ema
