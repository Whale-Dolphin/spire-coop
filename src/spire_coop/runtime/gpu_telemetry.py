"""Optional device-wide NVIDIA samples for each PPO update."""

import math
import subprocess
import threading
from statistics import fmean


class GpuTelemetry:
    def __init__(self, interval: float, device_id: str | None):
        self.interval = interval
        self.device_id = device_id
        self._samples: list[tuple[float, float, float]] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None

    def __enter__(self):
        if self.interval > 0:
            self._thread = threading.Thread(target=self._poll, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=4)

    def _poll(self):
        cmd = [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,power.draw,memory.used",
            "--format=csv,noheader,nounits",
        ]
        if self.device_id:
            cmd.append("--id=" + self.device_id)
        while not self._stop.is_set():
            try:
                output = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=3).stdout
                # Without a device UUID we can only attribute a single visible card.
                util, watts, mib = map(float, output.strip().split(","))
                if all(map(math.isfinite, (util, watts, mib))):
                    with self._lock:
                        self._samples.append((util, watts, mib))
            except FileNotFoundError:
                return
            except (ValueError, subprocess.SubprocessError):
                pass
            self._stop.wait(max(self.interval, 1.0))

    def drain(self) -> dict:
        if self.interval <= 0:
            return {}
        with self._lock:
            samples, self._samples = self._samples, []
        if not samples:
            return {"samples": 0}
        util, watts, mib = zip(*samples)
        return dict(
            samples=len(samples), util=round(fmean(util), 2), watts=round(fmean(watts), 2), peak_mib=max(mib)
        )
