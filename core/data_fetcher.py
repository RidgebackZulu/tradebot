import time
import requests
import config
from core.price_cache import PriceCache


class DataFetcher:
    """CoinGecko API client with delta-merge caching.

    Uses Demo API auth (x-cg-demo-api-key header).
    Requests days=1 which auto-returns 5-minutely data.
    """

    def __init__(self, event_bus):
        self.event_bus = event_bus
        self.cache = PriceCache(config.PRICE_CACHE_FILE)
        self.session = requests.Session()
        self.session.headers.update({
            "x-cg-demo-api-key": config.COINGECKO_API_KEY,
            "Accept": "application/json",
        })

    def fetch_and_update(self):
        """Fetch from CoinGecko, merge delta into cache, return full price series."""
        url = f"{config.COINGECKO_BASE_URL}/coins/bitcoin/market_chart"
        params = {"vs_currency": "usd", "days": "1"}

        try:
            self.event_bus.publish({
                "type": "log",
                "message": "Fetching Bitcoin price data from CoinGecko...",
                "level": "info",
            })
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
        except requests.RequestException as e:
            self.event_bus.publish({
                "type": "log",
                "message": f"CoinGecko fetch failed: {e}",
                "level": "error",
            })
            existing = self.cache.load()
            return existing.get("prices", [])

        new_prices = data.get("prices", [])
        new_volumes = data.get("total_volumes", [])

        existing = self.cache.load()
        merged = self._merge_delta(existing, new_prices, new_volumes)

        self.cache.save(merged)

        old_count = len(existing.get("prices", []))
        new_count = len(merged["prices"])
        delta = max(0, new_count - old_count) if old_count > 0 else new_count

        self.event_bus.publish({
            "type": "log",
            "message": f"Fetched {delta} new price points. Total: {new_count}",
            "level": "info",
        })
        self.event_bus.publish({
            "type": "price_update",
            "prices": merged["prices"][-288:],  # Last 24h at 5-min = 288 points
        })

        return merged["prices"]

    def _merge_delta(self, existing, new_prices, new_volumes):
        existing_ts = set(p[0] for p in existing.get("prices", []))
        merged_prices = list(existing.get("prices", []))
        merged_volumes = list(existing.get("volumes", []))

        existing_vol_ts = set(v[0] for v in merged_volumes)

        for p in new_prices:
            if p[0] not in existing_ts:
                merged_prices.append(p)
                existing_ts.add(p[0])

        for v in new_volumes:
            if v[0] not in existing_vol_ts:
                merged_volumes.append(v)
                existing_vol_ts.add(v[0])

        # Trim to last 24 hours
        cutoff = (time.time() - 86400) * 1000
        merged_prices = [p for p in merged_prices if p[0] >= cutoff]
        merged_prices.sort(key=lambda x: x[0])
        merged_volumes = [v for v in merged_volumes if v[0] >= cutoff]
        merged_volumes.sort(key=lambda x: x[0])

        return {
            "prices": merged_prices,
            "volumes": merged_volumes,
            "last_updated": time.time(),
        }
