"""Read CPU, memory and GPU usage for the current process."""

from __future__ import annotations

import os
import sys
import time
from typing import Any, Dict, List, Optional

import psutil


class GpuReader:
    """NVIDIA GPU usage through NVML (``pip install "inspectai-cli[gpu]"``).

    Utilization is per device (NVML does not split it by process); memory is
    reported both for this process and for the whole device.
    """

    def __init__(self) -> None:
        self.available = False
        self.error: Optional[str] = None
        self._nvml: Any = None
        self._handles: List[Any] = []
        try:
            import pynvml  # provided by the nvidia-ml-py package

            pynvml.nvmlInit()
            count = pynvml.nvmlDeviceGetCount()
            self._handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(count)]
            self._nvml = pynvml
            self.available = count > 0
            if not self.available:
                self.error = "no NVIDIA GPU found"
        except ImportError:
            self.error = "nvidia-ml-py not installed"
        except Exception as exc:  # NVML missing driver, etc.
            self.error = f"NVML unavailable: {exc}"

    def read(self, pid: int) -> List[Dict[str, Any]]:
        if not self.available:
            return []
        nvml = self._nvml
        out = []
        for index, handle in enumerate(self._handles):
            entry: Dict[str, Any] = {"index": index}
            try:
                util = nvml.nvmlDeviceGetUtilizationRates(handle)
                entry["util"] = util.gpu
            except Exception:
                entry["util"] = None
            try:
                mem = nvml.nvmlDeviceGetMemoryInfo(handle)
                entry["mem_used"] = mem.used
                entry["mem_total"] = mem.total
            except Exception:
                pass
            entry["proc_mem"] = self._process_memory(handle, pid)
            out.append(entry)
        return out

    def _process_memory(self, handle: Any, pid: int) -> Optional[int]:
        nvml = self._nvml
        total = None
        for getter in ("nvmlDeviceGetComputeRunningProcesses", "nvmlDeviceGetGraphicsRunningProcesses"):
            fn = getattr(nvml, getter, None)
            if fn is None:
                continue
            try:
                for proc in fn(handle):
                    if proc.pid == pid and proc.usedGpuMemory is not None:
                        total = (total or 0) + proc.usedGpuMemory
            except Exception:
                continue
        return total


def torch_cuda_memory() -> Optional[Dict[str, int]]:
    """Memory held by PyTorch's CUDA allocator, if the script already uses it."""
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        cuda = torch.cuda
        if not cuda.is_available() or not cuda.is_initialized():
            return None
        return {
            "allocated": int(cuda.memory_allocated()),
            "reserved": int(cuda.memory_reserved()),
            "peak_allocated": int(cuda.max_memory_allocated()),
        }
    except Exception:
        return None


class MetricsReader:
    def __init__(self, gpu: bool = True) -> None:
        self.pid = os.getpid()
        self.process = psutil.Process(self.pid)
        self.cpu_count = psutil.cpu_count() or 1
        self._last_cpu = self._cpu_seconds()
        self._last_wall = time.perf_counter()
        self.gpu = GpuReader() if gpu else None

    def _cpu_seconds(self) -> float:
        t = self.process.cpu_times()
        return t.user + t.system

    def cpu_percent(self) -> Optional[float]:
        """CPU used since the previous call, in percent of one core (None if too soon to tell)."""
        now = time.perf_counter()
        cpu = self._cpu_seconds()
        dt = now - self._last_wall
        if dt < 0.02:
            return None
        pct = max(0.0, (cpu - self._last_cpu) / dt * 100.0)
        self._last_cpu, self._last_wall = cpu, now
        return round(pct, 1)

    def read(self) -> Dict[str, Any]:
        proc = self.process
        cpu = self.cpu_percent()
        with proc.oneshot():
            mem = proc.memory_info()
            threads = proc.num_threads()
        sample: Dict[str, Any] = {
            "t": time.perf_counter(),
            "cpu_time": round(self._last_cpu, 4),  # total CPU seconds used by the process so far
            "cpu": cpu,  # percent of one core, like `top` (can exceed 100)
            "cpu_count": self.cpu_count,
            "rss": mem.rss,
            "threads": threads,
            "sys_mem": psutil.virtual_memory().percent,
        }
        if self.gpu is not None and self.gpu.available:
            sample["gpu"] = self.gpu.read(self.pid)
        torch_mem = torch_cuda_memory()
        if torch_mem is not None:
            sample["torch_cuda"] = torch_mem
        return sample
