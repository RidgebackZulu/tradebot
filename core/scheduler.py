import threading
import time
from datetime import datetime

from apscheduler.schedulers.background import BackgroundScheduler

import config
from core.data_fetcher import DataFetcher
from core.score_merger import ScoreMerger
from core.trader import Trader
from analysis.technical import TechnicalAnalysis
from analysis.sentiment import SentimentAnalysis
from ml.subprocess_runner import MLSubprocessRunner


class TradingScheduler:
    """Orchestrates the 15-minute trading cycle.

    Each cycle:
    1. Fetch price data from CoinGecko
    2. Run all 5 analysis engines in parallel
    3. Merge scores
    4. Execute trade
    5. Push events via SSE
    """

    def __init__(self, portfolio, event_bus):
        self.portfolio = portfolio
        self.event_bus = event_bus
        self.scheduler = BackgroundScheduler(daemon=True)
        self.data_fetcher = DataFetcher(event_bus)
        self.technical = TechnicalAnalysis()
        self.sentiment = SentimentAnalysis(event_bus)
        self.ml_runner = MLSubprocessRunner(event_bus)
        self.score_merger = ScoreMerger()
        self.trader = Trader(portfolio, event_bus)
        self._running = False
        self._countdown_thread = None
        self._next_cycle_time = None

    @property
    def running(self):
        return self._running

    def start(self):
        self._running = True
        # Run initial fetch immediately in a thread so start() returns fast
        threading.Thread(target=self._cycle, daemon=True).start()

        # Schedule repeating cycles
        self.scheduler.add_job(
            self._cycle,
            "interval",
            minutes=config.FETCH_INTERVAL_MINUTES,
            id="trade_cycle",
            replace_existing=True,
        )
        self.scheduler.start()
        self._start_countdown()

    def stop(self):
        self._running = False
        try:
            self.scheduler.shutdown(wait=False)
        except Exception:
            pass
        self.event_bus.publish({
            "type": "log",
            "message": "Trading bot stopped.",
            "level": "info",
        })

    def _cycle(self):
        """One full 15-minute analysis + trade cycle."""
        if not self._running:
            return

        cycle_start = time.time()
        self._next_cycle_time = cycle_start + config.FETCH_INTERVAL_MINUTES * 60

        self.event_bus.publish({
            "type": "log",
            "message": "=== Starting analysis cycle ===",
            "level": "info",
        })

        # Step 1: Fetch prices
        prices = self.data_fetcher.fetch_and_update()
        if not prices or len(prices) < 30:
            self.event_bus.publish({
                "type": "log",
                "message": "Insufficient price data. Skipping cycle.",
                "level": "warning",
            })
            return

        current_price = prices[-1][1]

        # Step 2: Technical analysis (fast, in-process)
        self.event_bus.publish({
            "type": "log",
            "message": "Running technical analysis...",
            "level": "info",
        })
        tech_score = self.technical.analyze(prices)
        tech_details = self.technical.get_details(prices)
        self.event_bus.publish({
            "type": "analysis_result",
            "engine": "technical",
            "score": tech_score,
            "details": tech_details,
        })
        # Detailed technical log
        self.event_bus.publish({
            "type": "log",
            "message": (
                f"[TA] RSI: {tech_details.get('rsi_value', '--')} "
                f"(score {tech_details.get('rsi_score', '--')}) | "
                f"EMA: {tech_details.get('ema_score', '--')} | "
                f"MACD: {tech_details.get('macd_score', '--')} | "
                f"BB: {tech_details.get('bollinger_score', '--')} | "
                f"Vol: {tech_details.get('volume_score', '--')} | "
                f"Price: ${tech_details.get('current_price', '--')}"
            ),
            "level": "analysis",
        })

        # Step 3: ML models (parallel subprocesses) + Sentiment (parallel API call)
        self.event_bus.publish({
            "type": "log",
            "message": "Launching ML models and sentiment analysis...",
            "level": "info",
        })

        # Launch ML subprocesses
        ml_futures = self.ml_runner.run_all(prices)

        # Run sentiment in parallel
        sentiment_score = self._run_sentiment()

        # Collect ML results (blocking)
        ml_scores = self.ml_runner.collect_results(ml_futures)

        # Step 4: Merge all scores
        all_scores = {
            "technical": tech_score,
            "lstm": ml_scores.get("lstm"),
            "informer": ml_scores.get("informer"),
            "neuralprophet": ml_scores.get("neuralprophet"),
            "sentiment": sentiment_score,
        }

        final_score = self.score_merger.merge(all_scores)

        self.event_bus.publish({
            "type": "log",
            "message": (
                f"Scores - Tech: {tech_score}, LSTM: {ml_scores.get('lstm')}, "
                f"Informer: {ml_scores.get('informer')}, NP: {ml_scores.get('neuralprophet')}, "
                f"Sentiment: {sentiment_score} => FINAL: {final_score}"
            ),
            "level": "info",
        })
        self.event_bus.publish({
            "type": "final_score",
            "score": final_score,
            "engine_scores": {k: v for k, v in all_scores.items()},
        })

        # Step 5: Execute trade
        self.event_bus.publish({
            "type": "log",
            "message": f"Executing trade decision at ${current_price:.2f}...",
            "level": "info",
        })
        self.trader.execute(final_score, current_price, all_scores)

        elapsed = time.time() - cycle_start
        self.event_bus.publish({
            "type": "log",
            "message": f"=== Cycle complete in {elapsed:.1f}s ===",
            "level": "info",
        })

    def _run_sentiment(self):
        try:
            return self.sentiment.analyze()
        except Exception as e:
            self.event_bus.publish({
                "type": "log",
                "message": f"Sentiment analysis error: {e}",
                "level": "error",
            })
            return 0.0

    def _start_countdown(self):
        def countdown_loop():
            while self._running:
                if self._next_cycle_time:
                    remaining = max(0, self._next_cycle_time - time.time())
                    self.event_bus.publish({
                        "type": "countdown",
                        "seconds_remaining": int(remaining),
                    })
                time.sleep(1)

        self._countdown_thread = threading.Thread(target=countdown_loop, daemon=True)
        self._countdown_thread.start()
