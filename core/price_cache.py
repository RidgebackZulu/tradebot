import json
import os
import threading


class PriceCache:
    """Thread-safe JSON file persistence for price data."""

    def __init__(self, filepath):
        self.filepath = filepath
        self._lock = threading.Lock()

    def load(self):
        with self._lock:
            if not os.path.exists(self.filepath):
                return {"prices": [], "volumes": [], "last_updated": 0}
            try:
                with open(self.filepath, "r") as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                return {"prices": [], "volumes": [], "last_updated": 0}

    def save(self, data):
        with self._lock:
            os.makedirs(os.path.dirname(self.filepath), exist_ok=True)
            with open(self.filepath, "w") as f:
                json.dump(data, f)
