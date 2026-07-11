"""Aggressive 15-minute trader optimized for short-term scalping.

Key principles:
1. Trade frequently - narrow HOLD zone (only ±5)
2. Always try to have a position - don't sit in cash waiting
3. Mean reversion on extreme readings - oversold bounces, overbought drops
4. Momentum following when signals align strongly
"""

import time


class Trader:
    """Converts final score to buy/sell/hold action with aggressive position sizing.

    AGGRESSIVE Score thresholds (for 15-min scalping):
        +50 to +100: ALL IN     (100% of cash)
        +25 to  +49: BUY        (60% of cash)
        +10 to  +24: LIGHT BUY  (30% of cash)
         -5 to   +9: HOLD       (very narrow!)
        -24 to   -6: LIGHT SELL (30% of sats)
        -49 to  -25: SELL       (60% of sats)
       -100 to  -50: SELL ALL   (100% of sats)

    Special cases:
    - If holding cash with no BTC and score is negative: BUY THE DIP
      (In 15-min windows, oversold conditions often bounce)
    - If score improves significantly from previous: momentum shift, act on it
    """

    # Aggressive thresholds - much lower than traditional trading
    THRESHOLDS = [
        (50,  "strong_buy",  1.00),
        (25,  "buy",         0.60),
        (10,  "light_buy",   0.30),
        (-5,  "hold",        0.00),   # Very narrow hold zone!
        (-24, "light_sell", -0.30),
        (-49, "sell",       -0.60),
        (-100, "strong_sell", -1.00),
    ]

    # Mean reversion thresholds for "buy the dip" / "sell the rip"
    OVERSOLD_THRESHOLD = -40   # Below this, consider contrarian buy
    OVERBOUGHT_THRESHOLD = 40  # Above this, consider contrarian sell

    def __init__(self, portfolio, event_bus):
        self.portfolio = portfolio
        self.event_bus = event_bus
        self._previous_score = None
        self._previous_price = None

    def execute(self, final_score, current_price, all_scores):
        action, fraction = self._determine_action(final_score)

        # Track momentum
        score_momentum = 0
        if self._previous_score is not None:
            score_momentum = final_score - self._previous_score

        price_change_pct = 0
        if self._previous_price is not None and self._previous_price > 0:
            price_change_pct = ((current_price - self._previous_price) / self._previous_price) * 100

        # === SPECIAL CASE 1: We have cash but no BTC ===
        # If bearish but we have nothing to sell, consider "buying the dip"
        if self.portfolio.satoshis < 100 and self.portfolio.cash > 1.0:
            if action in ("light_sell", "sell", "strong_sell", "hold"):
                # Score is negative/neutral but we have cash and no position
                # In 15-min windows, oversold conditions bounce - BUY THE DIP
                if final_score <= self.OVERSOLD_THRESHOLD:
                    # Very oversold - contrarian buy with 40% (expecting bounce)
                    self._log(f"CONTRARIAN: Score {final_score} is oversold, buying the dip")
                    action = "dip_buy"
                    fraction = 0.40
                elif final_score < -5:
                    # Mildly bearish - small entry to have a position (20%)
                    self._log(f"ENTRY: No position, taking small entry despite bearish score {final_score}")
                    action = "entry_buy"
                    fraction = 0.20
                elif action == "hold" and self.portfolio.cash > 50:
                    # In hold zone with significant cash - take a starter position
                    self._log(f"STARTER: Taking starter position in hold zone")
                    action = "starter_buy"
                    fraction = 0.15

        # === SPECIAL CASE 2: We have BTC but no cash ===
        # If bullish but we have nothing to buy with, consider taking profit
        if self.portfolio.cash < 1.0 and self.portfolio.satoshis > 100:
            if action in ("light_buy", "buy", "strong_buy"):
                if final_score >= self.OVERBOUGHT_THRESHOLD:
                    # Very overbought - take some profit expecting pullback
                    self._log(f"PROFIT: Score {final_score} is overbought, taking profit")
                    action = "profit_sell"
                    fraction = -0.30  # Sell 30%

        # === SPECIAL CASE 3: Momentum shift ===
        # If score improved significantly, act more aggressively
        if score_momentum > 15 and final_score > 0 and self.portfolio.cash > 1.0:
            self._log(f"MOMENTUM: Score improved by {score_momentum:.1f}, increasing buy")
            if fraction > 0:
                fraction = min(1.0, fraction * 1.5)
            elif fraction == 0:
                action = "momentum_buy"
                fraction = 0.25

        if score_momentum < -15 and final_score < 0 and self.portfolio.satoshis > 100:
            self._log(f"MOMENTUM: Score dropped by {abs(score_momentum):.1f}, increasing sell")
            if fraction < 0:
                fraction = max(-1.0, fraction * 1.5)
            elif fraction == 0:
                action = "momentum_sell"
                fraction = -0.25

        # Store for next cycle
        self._previous_score = final_score
        self._previous_price = current_price

        # Execute the trade
        if action == "hold":
            self._publish_trade("hold", 0, 0, current_price, final_score, all_scores)
            return

        if fraction > 0:
            # BUY
            available_cash = self.portfolio.cash
            spend = available_cash * fraction
            if spend < 0.01:
                self._publish_trade("hold", 0, 0, current_price, final_score, all_scores,
                                    note="Insufficient cash")
                return
            satoshis_bought = int((spend / current_price) * 1e8)
            if satoshis_bought < 1:
                self._publish_trade("hold", 0, 0, current_price, final_score, all_scores,
                                    note="Amount too small")
                return
            self.portfolio.buy(spend, satoshis_bought, current_price)
            self._publish_trade(action, spend, satoshis_bought, current_price,
                                final_score, all_scores)
        else:
            # SELL
            available_sats = self.portfolio.satoshis
            sell_sats = int(available_sats * abs(fraction))
            if sell_sats < 1:
                self._publish_trade("hold", 0, 0, current_price, final_score, all_scores,
                                    note="No satoshis to sell")
                return
            usd_received = (sell_sats / 1e8) * current_price
            self.portfolio.sell(usd_received, sell_sats, current_price)
            self._publish_trade(action, usd_received, sell_sats, current_price,
                                final_score, all_scores)

    def _determine_action(self, score):
        for threshold, action, fraction in self.THRESHOLDS:
            if score >= threshold:
                return action, fraction
        return "strong_sell", -1.00

    def _log(self, message):
        self.event_bus.publish({
            "type": "log",
            "message": f"[TRADER] {message}",
            "level": "info",
        })

    def _publish_trade(self, action, usd_amount, satoshis, price, score, all_scores, note=""):
        self.event_bus.publish({
            "type": "trade_executed",
            "action": action,
            "usd_amount": round(usd_amount, 2),
            "satoshis": satoshis,
            "price": round(price, 2),
            "final_score": round(score, 2),
            "engine_scores": {k: round(v, 2) if v is not None else None
                              for k, v in all_scores.items()},
            "portfolio": self.portfolio.to_dict(price),
            "note": note,
            "timestamp": time.time(),
        })
