"""Bitcoin Trading Bot - Flask Application.

Serves the single-page trading dashboard and provides:
- SSE endpoint for real-time event streaming
- REST endpoints for Start/Stop controls
- State retrieval for initial page load
"""

import json
import queue
import time
import threading

from flask import Flask, Response, jsonify, request, render_template

import config
from core.event_bus import EventBus
from core.portfolio import Portfolio
from core.scheduler import TradingScheduler
from core.price_cache import PriceCache

app = Flask(__name__)

# Global state
event_bus = EventBus()
portfolio = Portfolio()
scheduler = TradingScheduler(portfolio, event_bus)
price_cache = PriceCache(config.PRICE_CACHE_FILE)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/stream")
def stream():
    """Server-Sent Events endpoint for real-time updates."""
    q = event_bus.subscribe()

    def generate():
        try:
            while True:
                try:
                    data = q.get(timeout=15)
                    yield f"data: {json.dumps(data)}\n\n"
                except queue.Empty:
                    # Send heartbeat to keep connection alive
                    yield f"data: {json.dumps({'type': 'heartbeat'})}\n\n"
        except GeneratorExit:
            pass
        finally:
            event_bus.unsubscribe(q)

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.route("/api/start", methods=["POST"])
def start():
    """Start the trading bot with the specified starting cash."""
    if scheduler.running:
        return jsonify({"status": "already_running"})

    data = request.get_json(silent=True) or {}
    cash = float(data.get("cash", config.DEFAULT_STARTING_CASH))

    portfolio.initialize(cash)
    scheduler.start()

    event_bus.publish({
        "type": "log",
        "message": f"Trading bot started with ${cash:.2f}",
        "level": "info",
    })

    return jsonify({"status": "running", "cash": cash})


@app.route("/api/disabled_engines", methods=["POST"])
def set_disabled_engines():
    """Set which engines are excluded from the final score merge."""
    data = request.get_json(silent=True) or {}
    disabled = data.get("disabled", [])

    all_engines = {"technical", "lstm", "informer", "neuralprophet", "sentiment"}
    disabled_set = set(disabled) & all_engines

    if disabled_set == all_engines:
        return jsonify({"error": "Cannot disable all engines"}), 400

    scheduler.score_merger.disabled_engines = disabled_set

    enabled = all_engines - disabled_set
    event_bus.publish({
        "type": "log",
        "message": f"Score merge updated: enabled={sorted(enabled)}, disabled={sorted(disabled_set)}",
        "level": "info",
    })

    return jsonify({"disabled": sorted(disabled_set), "enabled": sorted(enabled)})


@app.route("/api/stop", methods=["POST"])
def stop():
    """Stop the trading bot."""
    if not scheduler.running:
        return jsonify({"status": "already_stopped"})

    scheduler.stop()

    # Get current price for final portfolio value
    cached = price_cache.load()
    prices = cached.get("prices", [])
    current_price = prices[-1][1] if prices else 0

    return jsonify({
        "status": "stopped",
        "portfolio": portfolio.to_dict(current_price),
    })


@app.route("/api/state")
def state():
    """Get current bot state: portfolio, prices, running status."""
    cached = price_cache.load()
    prices = cached.get("prices", [])
    current_price = prices[-1][1] if prices else 0

    return jsonify({
        "running": scheduler.running,
        "portfolio": portfolio.to_dict(current_price),
        "current_price": current_price,
        "price_count": len(prices),
    })


@app.route("/api/prices")
def get_prices():
    """Get cached price data for initial chart render."""
    cached = price_cache.load()
    return jsonify({
        "prices": cached.get("prices", []),
        "last_updated": cached.get("last_updated", 0),
    })


if __name__ == "__main__":
    print(f"Starting Bitcoin Trading Bot on http://localhost:{config.FLASK_PORT}")
    app.run(
        host="0.0.0.0",
        port=config.FLASK_PORT,
        debug=False,
        threaded=True,
    )
