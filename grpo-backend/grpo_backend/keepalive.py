"""GPU keepalive: prevents SLURM from killing the job for idleness.

Jubail (and most gpu-partition SLURM setups) monitor ``nvidia-smi`` GPU
utilization and terminate jobs that stay at 0% for too long. A FastAPI
inference server is idle most of the time between requests, so we need
*active* util, not just VRAM occupancy.

Two independent threads, enabled via config:

1. **Heartbeat matmul** (``_HeartbeatThread``) — every N seconds runs a tiny
   fp16 matmul on the model's device via ``GRPOEngine.heartbeat_matmul``.
   Synchronized with the engine's GPU lock so it never collides with a user
   generate call. ~2ms on an A100 — negligible power draw, but enough for
   nvidia-smi to register utilization > 0.

2. **nvidia-smi util logger** (``_NvidiaSmiLogThread``) — every M seconds
   shells out to ``nvidia-smi --query-gpu=utilization.gpu,memory.used
   --format=csv,noheader,nounits`` and logs + stores the latest reading.
   Purely observational — proves the heartbeat is working and surfaces the
   number in ``/readiness``.

Both are daemon threads; they die when the process exits. The logger is also
the source of ``ReadinessResponse.gpu_utilization_percent``.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

from .config import Settings
from .engine import GRPOEngine

log = logging.getLogger(__name__)


@dataclass
class KeepaliveState:
    """Shared observable state. Read by the /readiness endpoint."""

    heartbeat_running: bool = False
    nvidia_smi_running: bool = False
    last_heartbeat_unix: Optional[float] = None
    last_heartbeat_error: Optional[str] = None
    last_gpu_utilization_percent: Optional[int] = None
    last_gpu_memory_mib: Optional[int] = None
    _threads: list[threading.Thread] = field(default_factory=list)
    _stop: threading.Event = field(default_factory=threading.Event)


class _HeartbeatThread(threading.Thread):
    def __init__(self, engine: GRPOEngine, settings: Settings, state: KeepaliveState) -> None:
        super().__init__(name="grpo-keepalive-heartbeat", daemon=True)
        self.engine = engine
        self.settings = settings
        self.state = state

    def run(self) -> None:
        self.state.heartbeat_running = True
        interval = max(1.0, float(self.settings.keepalive_interval_seconds))
        size = int(self.settings.keepalive_matmul_size)
        log.info("[keepalive] heartbeat thread started; interval=%.1fs size=%d", interval, size)
        try:
            while not self.state._stop.wait(interval):
                try:
                    self.engine.heartbeat_matmul(size)
                    self.state.last_heartbeat_unix = time.time()
                    self.state.last_heartbeat_error = None
                except Exception as exc:
                    self.state.last_heartbeat_error = repr(exc)
                    log.warning("[keepalive] heartbeat matmul failed: %s", exc)
        finally:
            self.state.heartbeat_running = False
            log.info("[keepalive] heartbeat thread stopped.")


class _NvidiaSmiLogThread(threading.Thread):
    def __init__(self, settings: Settings, state: KeepaliveState) -> None:
        super().__init__(name="grpo-keepalive-nvsmi", daemon=True)
        self.settings = settings
        self.state = state

    def run(self) -> None:
        nvsmi = shutil.which("nvidia-smi")
        if not nvsmi:
            log.warning("[keepalive] nvidia-smi not found on PATH; logger disabled.")
            return
        self.state.nvidia_smi_running = True
        interval = max(1.0, float(self.settings.nvidia_smi_log_interval_seconds))
        log.info("[keepalive] nvidia-smi logger started; interval=%.1fs", interval)
        cmd = [
            nvsmi,
            "--query-gpu=utilization.gpu,memory.used",
            "--format=csv,noheader,nounits",
        ]
        try:
            while not self.state._stop.wait(interval):
                try:
                    out = subprocess.check_output(cmd, text=True, timeout=10).strip()
                except subprocess.SubprocessError as exc:
                    log.warning("[keepalive] nvidia-smi call failed: %s", exc)
                    continue
                # Lines look like: "3, 15234"  (per visible GPU)
                utils: list[int] = []
                mems: list[int] = []
                for line in out.splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 2:
                        try:
                            utils.append(int(parts[0]))
                            mems.append(int(parts[1]))
                        except ValueError:
                            continue
                if utils:
                    max_util = max(utils)
                    total_mem = sum(mems)
                    self.state.last_gpu_utilization_percent = max_util
                    self.state.last_gpu_memory_mib = total_mem
                    log.info("[keepalive] gpu_util=%d%% mem=%dMiB", max_util, total_mem)
        finally:
            self.state.nvidia_smi_running = False
            log.info("[keepalive] nvidia-smi logger stopped.")


def start_keepalive(engine: GRPOEngine, settings: Settings) -> KeepaliveState:
    state = KeepaliveState()
    if settings.keepalive_enabled:
        t = _HeartbeatThread(engine, settings, state)
        t.start()
        state._threads.append(t)
    else:
        log.info("[keepalive] heartbeat disabled (GRPO_KEEPALIVE_ENABLED=false).")
    if settings.nvidia_smi_log_enabled:
        t = _NvidiaSmiLogThread(settings, state)
        t.start()
        state._threads.append(t)
    else:
        log.info("[keepalive] nvidia-smi logger disabled (GRPO_NVIDIA_SMI_LOG_ENABLED=false).")
    return state


def stop_keepalive(state: KeepaliveState, timeout: float = 5.0) -> None:
    state._stop.set()
    for t in state._threads:
        t.join(timeout=timeout)
    state._threads.clear()
