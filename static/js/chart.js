/**
 * Chart.js configuration for Bitcoin price chart with trade markers.
 * Supports pan/scroll on Time axis to view older data.
 */

class ChartManager {
    constructor() {
        this.tradeCounter = 0;
        this.chart = null;
        this._atLiveEdge = true;
        this._allPrices = [];
        this._initChart();
    }

    _initChart() {
        const ctx = document.getElementById('price-chart').getContext('2d');
        const self = this;

        this.chart = new Chart(ctx, {
            type: 'line',
            data: {
                datasets: [{
                    label: 'BTC Price (USD)',
                    data: [],
                    borderColor: '#f7931a',
                    backgroundColor: 'rgba(247, 147, 26, 0.08)',
                    borderWidth: 2,
                    pointRadius: 0,
                    pointHoverRadius: 4,
                    fill: true,
                    tension: 0.2
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                animation: false,
                interaction: {
                    mode: 'index',
                    intersect: false
                },
                scales: {
                    x: {
                        type: 'time',
                        time: {
                            unit: 'hour',
                            displayFormats: { hour: 'HH:mm' },
                            tooltipFormat: 'MMM d, HH:mm'
                        },
                        grid: {
                            color: 'rgba(48, 54, 61, 0.5)',
                            drawBorder: false
                        },
                        ticks: {
                            color: '#8b949e',
                            font: { size: 10 },
                            maxTicksLimit: 12
                        }
                    },
                    y: {
                        grid: {
                            color: 'rgba(48, 54, 61, 0.5)',
                            drawBorder: false
                        },
                        ticks: {
                            color: '#8b949e',
                            font: { size: 10 },
                            callback: (v) => '$' + v.toLocaleString()
                        }
                    }
                },
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        backgroundColor: '#21262d',
                        titleColor: '#e6edf3',
                        bodyColor: '#8b949e',
                        borderColor: '#30363d',
                        borderWidth: 1,
                        callbacks: {
                            label: (ctx) => `$${ctx.parsed.y.toLocaleString(undefined, {minimumFractionDigits: 2})}`
                        }
                    },
                    annotation: {
                        annotations: {}
                    },
                    zoom: {
                        pan: {
                            enabled: true,
                            mode: 'x',
                            onPan: () => { self._atLiveEdge = false; self._updateResetBtn(); }
                        },
                        zoom: {
                            wheel: { enabled: true },
                            pinch: { enabled: true },
                            mode: 'x',
                            onZoom: () => { self._atLiveEdge = false; self._updateResetBtn(); }
                        },
                        limits: {
                            x: { minRange: 5 * 60 * 1000 } // minimum 5-minute visible range
                        }
                    }
                }
            }
        });
    }

    /**
     * Reset zoom/pan back to showing all data (live edge).
     */
    resetView() {
        this.chart.resetZoom();
        this._atLiveEdge = true;
        this._updateResetBtn();
    }

    _updateResetBtn() {
        const btn = document.getElementById('reset-view-btn');
        if (btn) {
            btn.classList.toggle('visible', !this._atLiveEdge);
        }
    }

    updatePrices(prices) {
        if (!prices || prices.length === 0) return;

        this._allPrices = prices;
        this.chart.data.datasets[0].data = prices.map(([ts, price]) => ({
            x: new Date(ts),
            y: price
        }));

        if (this._atLiveEdge) {
            // Reset zoom so the full dataset is visible at live edge
            this.chart.resetZoom();
        }

        this.chart.update('none');

        // Update current price display
        const latest = prices[prices.length - 1];
        if (latest) {
            document.getElementById('price-display').textContent =
                '$' + latest[1].toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2});
        }
    }

    addTradeMarker(trade) {
        if (trade.action === 'hold') return;

        const id = `trade-${this.tradeCounter++}`;
        const isBuy = trade.action.includes('buy');
        const color = isBuy ? '#3fb950' : '#f85149';
        const label = isBuy
            ? `BUY $${trade.usd_amount}`
            : `SELL $${trade.usd_amount}`;

        this.chart.options.plugins.annotation.annotations[id] = {
            type: 'point',
            xValue: new Date(trade.timestamp * 1000),
            yValue: trade.price,
            backgroundColor: color,
            borderColor: color,
            borderWidth: 2,
            radius: 6,
            label: {
                display: true,
                content: label,
                position: 'start',
                backgroundColor: color + '22',
                color: color,
                font: { size: 9, weight: 'bold' },
                padding: 3
            }
        };
        this.chart.update();
    }

    async loadInitialPrices() {
        try {
            const res = await fetch('/api/prices');
            const data = await res.json();
            if (data.prices && data.prices.length > 0) {
                this.updatePrices(data.prices);
            }
        } catch (e) {
            console.error('Failed to load initial prices:', e);
        }
    }
}

// Initialize on DOM load
window.addEventListener('DOMContentLoaded', () => {
    window.chartManager = new ChartManager();
    window.chartManager.loadInitialPrices();

    const resetBtn = document.getElementById('reset-view-btn');
    if (resetBtn) {
        resetBtn.addEventListener('click', () => window.chartManager.resetView());
    }
});
