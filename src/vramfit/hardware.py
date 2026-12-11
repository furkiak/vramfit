"""Finds the GPU memory and system RAM without third-party packages."""
from __future__ import annotations

import ctypes
import glob
import platform
import shutil
import subprocess
from dataclasses import dataclass, field

GIB = 1024 ** 3


@dataclass
class Gpu:
    name: str
    vram_gib: float
    source: str


@dataclass
class Hardware:
    gpus: list[Gpu] = field(default_factory=list)
    ram_gib: float = 0.0
    unified: bool = False  # Apple Silicon: the GPU uses system RAM

    @property
    def vram_gib(self) -> float:
        # llama.cpp / Ollama split layers across GPUs, so their memory adds up.
        return sum(g.vram_gib for g in self.gpus)


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _nvidia() -> list[Gpu]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    out = _run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
    gpus = []
    for line in out.strip().splitlines():
        name, _, mib = line.rpartition(",")
        try:
            gpus.append(Gpu(name.strip(), float(mib) / 1024, "nvidia-smi"))
        except ValueError:
            continue
    return gpus


def _windows_registry() -> list[Gpu]:
    """Display adapters' dedicated memory (qwMemorySize is correct above 4 GB, unlike WMI)."""
    try:
        import winreg
    except ImportError:
        return []
    root = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    gpus: list[Gpu] = []
    try:
        cls = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, root)
    except OSError:
        return []
    for i in range(64):
        try:
            sub = winreg.EnumKey(cls, i)
        except OSError:
            break
        if not sub.isdigit():
            continue
        try:
            key = winreg.OpenKey(cls, sub)
            size, _ = winreg.QueryValueEx(key, "HardwareInformation.qwMemorySize")
            name, _ = winreg.QueryValueEx(key, "DriverDesc")
        except OSError:
            continue
        if isinstance(size, bytes):
            size = int.from_bytes(size, "little")
        if size and size >= 512 * 1024 ** 2:  # skip virtual adapters
            gpus.append(Gpu(str(name), size / GIB, "registry"))
    return gpus


def _linux_amd() -> list[Gpu]:
    gpus = []
    for path in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_total")):
        try:
            with open(path) as f:
                size = int(f.read().strip())
        except (OSError, ValueError):
            continue
        if size > 0:
            gpus.append(Gpu(f"AMD GPU ({path.split('/')[4]})", size / GIB, "sysfs"))
    return gpus


def _ram_gib() -> float:
    system = platform.system()
    if system == "Windows":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.ullTotalPhys / GIB
        return 0.0
    if system == "Darwin":
        out = _run(["sysctl", "-n", "hw.memsize"])
        return int(out) / GIB if out.strip().isdigit() else 0.0
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024 / GIB
    except OSError:
        pass
    return 0.0


def detect() -> Hardware:
    hw = Hardware(ram_gib=_ram_gib())
    system = platform.system()

    if system == "Darwin" and platform.machine() == "arm64":
        # Metal may use about 75% of unified memory by default (recommendedMaxWorkingSetSize).
        hw.unified = True
        hw.gpus = [Gpu("Apple Silicon (unified memory)", hw.ram_gib * 0.75, "sysctl")]
        hw.ram_gib *= 0.25
        return hw

    hw.gpus = _nvidia()
    if not hw.gpus and system == "Windows":
        hw.gpus = _windows_registry()
    if not hw.gpus and system == "Linux":
        hw.gpus = _linux_amd()
    return hw
