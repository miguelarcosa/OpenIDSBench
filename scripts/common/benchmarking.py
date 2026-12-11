
#!/usr/bin/env python3
"""
OpenIDSBench - Common resource benchmarking utilities.

Measures:
- wall-clock time
- process CPU time
- RSS at start/end
- peak RSS sampled during execution
- approximate average CPU cores used

The same monitor can be reused by audit, cleaning, preprocessing and model scripts.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import asdict, dataclass

import psutil


@dataclass
class ResourceMetrics:
    wall_time_s: float
    process_cpu_time_s: float
    rss_start_mb: float
    rss_end_mb: float
    peak_rss_mb: float
    avg_cpu_cores_used: float

    def to_dict(self) -> dict:
        return asdict(self)


class ResourceMonitor:
    def __init__(self, sample_interval_s: float = 0.05):
        self.sample_interval_s = sample_interval_s
        self.process = psutil.Process(os.getpid())
        self._stop_event = threading.Event()
        self._thread = None
        self._peak_rss = 0
        self._rss_start = None
        self._wall_start = None
        self._cpu_start = None
        self.metrics = None
        self._running = False

    def _sample_memory(self):
        while not self._stop_event.is_set():
            try:
                rss = self.process.memory_info().rss
                self._peak_rss = max(self._peak_rss, rss)
            except psutil.Error:
                pass
            self._stop_event.wait(self.sample_interval_s)

    def start(self):
        if self._running:
            raise RuntimeError("ResourceMonitor is already running.")

        self._stop_event.clear()
        self._rss_start = self.process.memory_info().rss
        self._peak_rss = self._rss_start

        cpu = self.process.cpu_times()
        self._cpu_start = cpu.user + cpu.system
        self._wall_start = time.perf_counter()

        self._thread = threading.Thread(target=self._sample_memory, daemon=True)
        self._thread.start()
        self._running = True
        return self

    def stop(self) -> ResourceMetrics:
        if not self._running:
            raise RuntimeError("ResourceMonitor is not running.")

        wall_end = time.perf_counter()
        cpu = self.process.cpu_times()
        cpu_end = cpu.user + cpu.system

        try:
            rss_end = self.process.memory_info().rss
            self._peak_rss = max(self._peak_rss, rss_end)
        except psutil.Error:
            rss_end = self._peak_rss

        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(0.2, self.sample_interval_s * 4))

        wall_time = max(wall_end - self._wall_start, 1e-12)
        cpu_time = max(cpu_end - self._cpu_start, 0.0)

        self.metrics = ResourceMetrics(
            wall_time_s=float(wall_time),
            process_cpu_time_s=float(cpu_time),
            rss_start_mb=float(self._rss_start / (1024**2)),
            rss_end_mb=float(rss_end / (1024**2)),
            peak_rss_mb=float(self._peak_rss / (1024**2)),
            avg_cpu_cores_used=float(cpu_time / wall_time),
        )
        self._running = False
        return self.metrics

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        return False
