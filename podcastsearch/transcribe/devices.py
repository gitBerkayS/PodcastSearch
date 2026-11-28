"""CPUs and NVIDIA GPUs this machine can offer to Parakeet."""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from podcastsearch.transcribe.runtimes import cuda_build_installed, cuda_runtime_ready


@dataclass(frozen=True)
class ComputeDevice:
    id: str
    kind: str
    index: int
    name: str
    detail: str
    memory_mb: int
    usable: bool
    recommended: bool
    note: str
    prefix: str

    @property
    def provider(self) -> str:
        return "cuda" if self.kind == "gpu" else "cpu"

    def selector_label(self) -> str:
        label = f"{self.prefix} — {self.name}"
        if self.detail:
            label += f", {self.detail}"
        if self.recommended:
            label += " (recommended)"
        elif not self.usable:
            label += " (unavailable)"
        return label


def sherpa_installed() -> bool:
    return importlib.util.find_spec("sherpa_onnx") is not None


def sherpa_cuda_library_names() -> list[str]:
    """Shared libraries that mean this sherpa-onnx build can run CUDA."""
    spec = importlib.util.find_spec("sherpa_onnx")
    if spec is None or not spec.origin:
        return []
    root = Path(spec.origin).resolve().parent
    names: list[str] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if "cuda" not in path.name.lower():
            continue
        if path.suffix.lower() not in {".dll", ".so", ".dylib"}:
            continue
        names.append(path.name)
    return names


def detect_devices() -> list[ComputeDevice]:
    """List the CPU and any NVIDIA GPUs, and mark the fastest usable one."""
    threads = os.cpu_count() or 1
    cpu = ComputeDevice(
        id="cpu",
        kind="cpu",
        index=0,
        name=_cpu_name(),
        detail=f"{threads} threads",
        memory_mb=0,
        usable=True,
        recommended=False,
        note="",
        prefix="CPU",
    )
    gpus = _nvidia_gpus()
    cuda_ready = cuda_runtime_ready() and (cuda_build_installed() or bool(sherpa_cuda_library_names()))
    if sys.platform == "darwin":
        gpu_reason = "Mac uses the CPU build. NVIDIA CUDA wheels do not run on macOS"
    elif not cuda_build_installed():
        gpu_reason = "the separate CUDA build is not installed"
    elif not cuda_ready:
        gpu_reason = "the CUDA 12 libraries are not installed for that build"
    else:
        gpu_reason = ""
    show_index = len(gpus) > 1
    devices = [cpu]
    for index, name, memory_mb in gpus:
        devices.append(
            ComputeDevice(
                id=f"cuda:{index}",
                kind="gpu",
                index=index,
                name=name,
                detail=_memory_label(memory_mb),
                memory_mb=memory_mb,
                usable=cuda_ready,
                recommended=False,
                note="",
                prefix=f"GPU {index}" if show_index else "GPU",
            )
        )
    return _with_recommendation(devices, gpu_reason)


def _with_recommendation(devices: list[ComputeDevice], gpu_reason: str) -> list[ComputeDevice]:
    usable_gpus = [device for device in devices if device.kind == "gpu" and device.usable]
    if usable_gpus:
        best = max(usable_gpus, key=lambda device: (device.memory_mb, -device.index))
        best_id = best.id
    else:
        best_id = "cpu"
    gpus = [device for device in devices if device.kind == "gpu"]
    ranked: list[ComputeDevice] = []
    for device in devices:
        recommended = device.id == best_id
        ranked.append(
            replace(
                device,
                recommended=recommended,
                note=_note(device, recommended, gpus, gpu_reason),
            )
        )
    return ranked


def _note(
    device: ComputeDevice,
    recommended: bool,
    gpus: list[ComputeDevice],
    gpu_reason: str,
) -> str:
    gpu_list = ", ".join(gpu.name for gpu in gpus)
    if device.kind == "gpu" and device.usable and recommended:
        return "Recommended. This GPU runs Parakeet faster than the CPU."
    if device.kind == "gpu" and device.usable:
        return "Usable. Another GPU has more memory and is marked recommended."
    if device.kind == "gpu":
        return (
            f"This GPU is faster for Parakeet. {gpu_reason[0].upper() + gpu_reason[1:]}, "
            "so transcription cannot use it."
        )
    if recommended and gpus and not any(gpu.usable for gpu in gpus):
        return (
            "Recommended. It is the fastest device this install can run. "
            f"{gpu_list} would be faster with a CUDA build of sherpa-onnx."
        )
    if recommended:
        return "Recommended. No NVIDIA GPU was detected."
    return "Usable. The recommended GPU is faster for this model."


def _cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                value, _kind = winreg.QueryValueEx(key, "ProcessorNameString")
            name = " ".join(str(value).split())
            if name:
                return name
        except OSError:
            pass
    name = " ".join((platform.processor() or "").split())
    return name or "CPU"


def gpu_identity(index: int) -> tuple[str, int]:
    """Name and total memory of one NVIDIA GPU. Memory is 0 when unknown."""
    for gpu_index, name, memory_mb in _nvidia_gpus():
        if gpu_index == index:
            return name, memory_mb
    return f"GPU {index}", 0


def _nvidia_gpus() -> list[tuple[int, str, int]]:
    executable = _nvidia_smi()
    if executable is None:
        return []
    try:
        completed = subprocess.run(
            [
                executable,
                "--query-gpu=index,name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if completed.returncode != 0:
        return []
    gpus: list[tuple[int, str, int]] = []
    for line in completed.stdout.splitlines():
        parsed = _parse_gpu_line(line)
        if parsed is not None:
            gpus.append(parsed)
    return gpus


def _nvidia_smi() -> str | None:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    system_root = os.environ.get("SystemRoot", r"C:\Windows")
    candidates = [
        Path(system_root) / "System32" / "nvidia-smi.exe",
        Path(r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def _parse_gpu_line(line: str) -> tuple[int, str, int] | None:
    parts = [part.strip() for part in line.split(",")]
    if len(parts) < 3:
        return None
    try:
        index = int(parts[0])
        memory_mb = int(float(parts[-1]))
    except ValueError:
        return None
    name = ", ".join(parts[1:-1]).strip() or f"GPU {index}"
    return index, name, memory_mb


def _memory_label(memory_mb: int) -> str:
    if memory_mb > 0 and memory_mb % 1024 == 0:
        return f"{memory_mb // 1024} GB"
    return f"{memory_mb} MiB"
