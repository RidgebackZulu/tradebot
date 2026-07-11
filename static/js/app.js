/**
 * Trading Bot frontend application.
 * Manages SSE connection, controls, event dispatch, and UI updates.
 */

class TradingApp {
    constructor() {
        this.eventSource = null;
        this.running = false;
        this.disabledEngines = new Set();
        this.allEngines = ['technical', 'lstm', 'informer', 'neuralprophet', 'sentiment'];

        // DOM refs
        this.startBtn = document.getElementById('start-btn');
        this.stopBtn = document.getElementById('stop-btn');
        this.cashInput = document.getElementById('cash-input');
        this.statusIndicator = document.getElementById('status-indicator');
        this.countdown = document.getElementById('countdown');
        this.logEntries = document.getElementById('log-entries');
        this.toggleError = document.getElementById('toggle-error');

        this.cashDisplay = document.getElementById('cash-display');
        this.satsDisplay = document.getElementById('sats-display');
        this.priceDisplay = document.getElementById('price-display');
        this.totalDisplay = document.getElementById('total-display');
        this.pnlDisplay = document.getElementById('pnl-display');
        this.tradesDisplay = document.getElementById('trades-display');

        // Bind events
        this.startBtn.addEventListener('click', () => this.start());
        this.stopBtn.addEventListener('click', () => this.stop());

        // Bind gauge toggle clicks
        document.querySelectorAll('.score-toggleable').forEach(gauge => {
            gauge.addEventListener('click', () => this.toggleEngine(gauge));
        });

        // Load initial state
        this._loadState();
    }

    toggleEngine(gauge) {
        const engine = gauge.dataset.engine;
        const statusEl = gauge.querySelector('.gauge-status');

        if (this.disabledEngines.has(engine)) {
            // Re-enable
            this.disabledEngines.delete(engine);
            gauge.classList.remove('score-disabled');
            statusEl.textContent = 'ON';
            this.toggleError.textContent = '';
        } else {
            // Check: cannot disable all engines
            const enabledCount = this.allEngines.length - this.disabledEngines.size;
            if (enabledCount <= 1) {
                this.toggleError.textContent = 'Cannot disable all engines - at least one must remain active';
                setTimeout(() => { this.toggleError.textContent = ''; }, 3000);
                return;
            }
            this.disabledEngines.add(engine);
            gauge.classList.add('score-disabled');
            statusEl.textContent = 'OFF';
            this.toggleError.textContent = '';
        }

        // Notify backend
        this._syncDisabledEngines();
    }

    async _syncDisabledEngines() {
        try {
            await fetch('/api/disabled_engines', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ disabled: Array.from(this.disabledEngines) })
            });
        } catch (e) {
            // Non-critical
        }
    }

    async start() {
        const cash = parseFloat(this.cashInput.value) || 100;

        try {
            const res = await fetch('/api/start', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ cash })
            });
            const data = await res.json();

            if (data.status === 'running' || data.status === 'already_running') {
                this.running = true;
                this.startBtn.disabled = true;
                this.stopBtn.disabled = false;
                this.cashInput.disabled = true;
                this.statusIndicator.textContent = 'RUNNING';
                this.statusIndicator.className = 'status status-running';
                this.connectSSE();
                // Sync current disabled engines to backend
                this._syncDisabledEngines();
            }
        } catch (e) {
            this.addLog('Failed to start bot: ' + e.message, 'error');
        }
    }

    async stop() {
        try {
            const res = await fetch('/api/stop', { method: 'POST' });
            const data = await res.json();

            this.running = false;
            this.startBtn.disabled = false;
            this.stopBtn.disabled = true;
            this.cashInput.disabled = false;
            this.statusIndicator.textContent = 'STOPPED';
            this.statusIndicator.className = 'status status-stopped';
            this.countdown.textContent = '--:--';

            if (this.eventSource) {
                this.eventSource.close();
                this.eventSource = null;
            }

            if (data.portfolio) {
                this.updatePortfolio(data.portfolio);
            }
        } catch (e) {
            this.addLog('Failed to stop bot: ' + e.message, 'error');
        }
    }

    connectSSE() {
        if (this.eventSource) {
            this.eventSource.close();
        }

        this.eventSource = new EventSource('/api/stream');

        this.eventSource.onmessage = (event) => {
            try {
                const data = JSON.parse(event.data);
                this.handleEvent(data);
            } catch (e) {
                // Ignore parse errors
            }
        };

        this.eventSource.onerror = () => {
            if (this.running) {
                setTimeout(() => this.connectSSE(), 3000);
            }
        };
    }

    handleEvent(data) {
        switch (data.type) {
            case 'price_update':
                if (window.chartManager) {
                    window.chartManager.updatePrices(data.prices);
                }
                break;

            case 'analysis_result':
                this.updateScoreGauge(data.engine, data.score);
                break;

            case 'final_score':
                this.updateScoreGauge('final', data.score);
                if (data.engine_scores) {
                    for (const [engine, score] of Object.entries(data.engine_scores)) {
                        if (score !== null) {
                            this.updateScoreGauge(engine, score);
                        }
                    }
                }
                break;

            case 'trade_executed':
                if (window.chartManager) {
                    window.chartManager.addTradeMarker(data);
                }
                if (data.portfolio) {
                    this.updatePortfolio(data.portfolio);
                }
                this.addLog(this.formatTrade(data),
                    data.action.includes('buy') ? 'buy' :
                    data.action.includes('sell') ? 'sell' : 'hold');
                break;

            case 'countdown':
                this.updateCountdown(data.seconds_remaining);
                break;

            case 'log':
                this.addLog(data.message, data.level || 'info');
                break;

            case 'heartbeat':
                break;
        }
    }

    updateScoreGauge(engine, score) {
        const gauge = document.getElementById(`gauge-${engine}`);
        if (!gauge) return;

        const valueEl = gauge.querySelector('.gauge-value');
        if (valueEl) {
            valueEl.textContent = score !== null ? Math.round(score) : '--';
        }

        // Color class - still show color even when disabled (score is still computed)
        gauge.classList.remove('score-bullish', 'score-bearish', 'score-neutral');
        if (score === null || score === undefined) return;
        if (!gauge.classList.contains('score-disabled')) {
            if (score > 20) gauge.classList.add('score-bullish');
            else if (score < -20) gauge.classList.add('score-bearish');
            else gauge.classList.add('score-neutral');
        }
    }

    updatePortfolio(portfolio) {
        if (!portfolio) return;

        this.cashDisplay.textContent = '$' + (portfolio.cash || 0).toFixed(2);
        this.satsDisplay.textContent = (portfolio.satoshis || 0).toLocaleString();
        this.tradesDisplay.textContent = portfolio.trade_count || 0;

        if (portfolio.total_value !== undefined) {
            this.totalDisplay.textContent = '$' + portfolio.total_value.toFixed(2);
        }

        if (portfolio.profit_loss !== undefined) {
            const pnl = portfolio.profit_loss;
            this.pnlDisplay.textContent = (pnl >= 0 ? '+' : '') + '$' + pnl.toFixed(2);
            this.pnlDisplay.className = 'stat-value ' + (pnl >= 0 ? 'positive' : 'negative');
        }
    }

    updateCountdown(seconds) {
        if (seconds <= 0) {
            this.countdown.textContent = '00:00';
            return;
        }
        const m = Math.floor(seconds / 60);
        const s = seconds % 60;
        this.countdown.textContent = `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
    }

    formatTrade(data) {
        const action = data.action.toUpperCase().replace('_', ' ');
        if (data.action === 'hold') {
            return `[HOLD] Score: ${data.final_score} | Price: $${data.price.toLocaleString()}${data.note ? ' (' + data.note + ')' : ''}`;
        }
        const isBuy = data.action.includes('buy');
        const verb = isBuy ? 'Bought' : 'Sold';
        return `[${action}] ${verb} ${data.satoshis.toLocaleString()} sats for $${data.usd_amount.toFixed(2)} @ $${data.price.toLocaleString()} | Score: ${data.final_score}`;
    }

    addLog(message, level) {
        const entry = document.createElement('div');
        entry.className = `log-entry log-${level}`;

        const now = new Date();
        const time = `${String(now.getHours()).padStart(2, '0')}:${String(now.getMinutes()).padStart(2, '0')}:${String(now.getSeconds()).padStart(2, '0')}`;

        entry.innerHTML = `<span class="log-time">${time}</span>${this._escapeHtml(message)}`;
        this.logEntries.prepend(entry);

        // Limit log entries
        while (this.logEntries.children.length > 500) {
            this.logEntries.removeChild(this.logEntries.lastChild);
        }
    }

    _escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }

    async _loadState() {
        try {
            const res = await fetch('/api/state');
            const data = await res.json();

            if (data.running) {
                this.running = true;
                this.startBtn.disabled = true;
                this.stopBtn.disabled = false;
                this.cashInput.disabled = true;
                this.statusIndicator.textContent = 'RUNNING';
                this.statusIndicator.className = 'status status-running';
                this.connectSSE();
            }

            if (data.portfolio) {
                this.updatePortfolio(data.portfolio);
            }
        } catch (e) {
            // Server may not be ready yet
        }
    }
}

// Initialize on DOM load
window.addEventListener('DOMContentLoaded', () => {
    window.app = new TradingApp();
});
