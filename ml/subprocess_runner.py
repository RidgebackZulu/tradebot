"""Spawns and manages ML model subprocesses in parallel.

Each model runs as a separate Python process for:
- Process isolation (crash safety)
- Independent MPS device access
- Timeout enforcement

IPC protocol: parent writes JSON to stdin, reads JSON score from stdout.
"""

import subprocess
import json
import threading
import sys
import config


PROJECT_ROOT = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))

MODELS = {
    "lstm": "ml.lstm_worker",
    "informer": "ml.informer_worker",
    "neuralprophet": "ml.neuralprophet_worker",
}


class MLSubprocessRunner:
    def __init__(self, event_bus):
        self.event_bus = event_bus

    def run_all(self, prices):
        """Launch all 3 ML models as subprocesses in parallel.

        Returns dict with 'threads' and 'results' for collect_results().
        """
        results = {}
        lock = threading.Lock()
        threads = {}

        for name, module in MODELS.items():
            t = threading.Thread(
                target=self._run_model,
                args=(name, module, prices, results, lock),
                daemon=True,
            )
            t.start()
            threads[name] = t

        return {"threads": threads, "results": results}

    def collect_results(self, futures):
        """Wait for all subprocess threads to complete."""
        timeout = config.ML_SUBPROCESS_TIMEOUT + 10
        for name, t in futures["threads"].items():
            t.join(timeout=timeout)
            if t.is_alive():
                self.event_bus.publish({
                    "type": "log",
                    "message": f"ML model {name} thread still alive after timeout",
                    "level": "warning",
                })
        return futures["results"]

    def _run_model(self, name, module, prices, results, lock):
        try:
            self.event_bus.publish({
                "type": "log",
                "message": f"Starting {name.upper()} model subprocess...",
                "level": "info",
            })

            proc = subprocess.Popen(
                [sys.executable, "-m", module],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=PROJECT_ROOT,
            )

            input_data = json.dumps({"prices": prices}).encode()
            stdout, stderr = proc.communicate(
                input=input_data,
                timeout=config.ML_SUBPROCESS_TIMEOUT,
            )

            if proc.returncode == 0 and stdout:
                result = json.loads(stdout.decode())
                score = float(result["score"])
                with lock:
                    results[name] = score

                self.event_bus.publish({
                    "type": "analysis_result",
                    "engine": name,
                    "score": score,
                    "details": result.get("details", {}),
                })
                self.event_bus.publish({
                    "type": "log",
                    "message": f"{name.upper()} model complete: score={score}",
                    "level": "info",
                })
            else:
                err_msg = stderr.decode()[:300] if stderr else "no output"
                self.event_bus.publish({
                    "type": "log",
                    "message": f"{name.upper()} model failed (rc={proc.returncode}): {err_msg}",
                    "level": "error",
                })
                with lock:
                    results[name] = None

        except subprocess.TimeoutExpired:
            self.event_bus.publish({
                "type": "log",
                "message": f"{name.upper()} model timed out after {config.ML_SUBPROCESS_TIMEOUT}s",
                "level": "error",
            })
            try:
                proc.kill()
            except Exception:
                pass
            with lock:
                results[name] = None

        except Exception as e:
            self.event_bus.publish({
                "type": "log",
                "message": f"{name.upper()} model error: {e}",
                "level": "error",
            })
            with lock:
                results[name] = None
