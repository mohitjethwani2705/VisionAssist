"""CPU/GPU detection and hardware-aware defaults."""
from __future__ import annotations

import os
import platform
from dataclasses import dataclass, asdict


@dataclass
class Hardware:
    os: str
    cpu: str
    physical_cores: int
    logical_cores: int
    ram_gb: float
    cuda: bool
    cuda_name: str
    mps: bool
    tier: str            # "low" | "mid" | "high"

    def as_dict(self) -> dict:
        return asdict(self)


def _cpu_name() -> str:
    name = platform.processor() or ""
    if os.name == "nt":
        try:
            import winreg  # noqa: PLC0415
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            name = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    elif os.path.exists("/proc/cpuinfo"):
        for line in open("/proc/cpuinfo", encoding="utf-8", errors="ignore"):
            if line.startswith("model name"):
                name = line.split(":", 1)[1].strip()
                break
    return name or "unknown CPU"


_CACHE: Hardware | None = None


def detect(check_torch: bool = True) -> Hardware:
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    try:
        import psutil
        phys = psutil.cpu_count(logical=False) or 1
        logical = psutil.cpu_count(logical=True) or phys
        ram = psutil.virtual_memory().total / 1024 ** 3
    except Exception:  # noqa: BLE001
        logical = os.cpu_count() or 1
        phys, ram = max(1, logical // 2), 0.0
    cuda, cuda_name, mps = False, "", False
    if check_torch:
        try:
            import torch
            cuda = bool(torch.cuda.is_available())
            cuda_name = torch.cuda.get_device_name(0) if cuda else ""
            mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        except Exception:  # noqa: BLE001
            pass
    if cuda:
        tier = "high"
    elif phys >= 6:
        tier = "mid"
    else:
        tier = "low"
    _CACHE = Hardware(platform.platform(), _cpu_name(), phys, logical, round(ram, 1), cuda, cuda_name, mps, tier)
    return _CACHE
