"""Choose the sherpa-onnx install. CPU and CUDA wheels share the package name, so they live in separate venvs."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from podcastsearch.io import ROOT

CUDA_REQUIREMENTS = "requirements-cuda.txt"
CUDA_FIND_LINKS = "https://k2-fsa.github.io/sherpa/onnx/cuda.html"


def cuda_venv_dir() -> Path:
    return ROOT / ".venv-cuda"


def cuda_python() -> Path | None:
    if sys.platform == "win32":
        candidate = cuda_venv_dir() / "Scripts" / "python.exe"
    else:
        candidate = cuda_venv_dir() / "bin" / "python"
    if candidate.is_file():
        return candidate
    return None


def nvidia_library_dirs() -> list[Path]:
    """CUDA 12 DLL directories from the NVIDIA pip packages."""
    site = cuda_venv_dir() / "Lib" / "site-packages" / "nvidia"
    if not site.is_dir():
        return []
    return sorted({path.parent for path in site.glob("*/*/*.dll") if path.parent.is_dir()})


def cuda_runtime_ready() -> bool:
    """True when the CUDA build can load ``cublasLt64_12.dll``."""
    if any(path.name.lower() == "cublaslt64_12.dll" for directory in nvidia_library_dirs() for path in directory.glob("*.dll")):
        return True
    return _dll_on_path("cublasLt64_12.dll")


def prepare_cuda_runtime() -> None:
    """Expose CUDA 12 libraries before sherpa loads its GPU provider."""
    directories = nvidia_library_dirs()
    if not directories:
        return
    for directory in directories:
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(directory))
    current = os.environ.get("PATH", "")
    prefix = os.pathsep.join(str(directory) for directory in directories)
    os.environ["PATH"] = prefix + (os.pathsep + current if current else "")


def cuda_build_installed() -> bool:
    """True when the separate NVIDIA build is installed. Always false on macOS."""
    if sys.platform == "darwin":
        return False
    python = cuda_python()
    if python is None:
        return False
    roots = [
        cuda_venv_dir() / "Lib" / "site-packages" / "sherpa_onnx" / "__init__.py",
    ]
    roots.extend(cuda_venv_dir().glob("lib/python*/site-packages/sherpa_onnx/__init__.py"))
    return any(path.is_file() for path in roots)


def python_for_provider(provider: str) -> Path:
    """Interpreter that can run ``provider``. CUDA requires ``.venv-cuda``."""
    if provider == "cpu":
        return Path(sys.executable)
    if provider != "cuda":
        raise ValueError(f"provider must be cpu or cuda, got {provider!r}")
    if sys.platform == "darwin":
        raise RuntimeError(
            "Mac uses the CPU build of sherpa-onnx. "
            "NVIDIA CUDA wheels are published for Windows and Linux only."
        )
    python = cuda_python()
    if python is None or not cuda_build_installed():
        raise RuntimeError(
            "The CUDA build is not installed. Create .venv-cuda with Python 3.11 "
            f"and install {CUDA_REQUIREMENTS} using the find-links page {CUDA_FIND_LINKS}."
        )
    return python


def uses_current_interpreter(provider: str) -> bool:
    return python_for_provider(provider).resolve() == Path(sys.executable).resolve()


def _dll_on_path(name: str) -> bool:
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if entry and (Path(entry) / name).is_file():
            return True
    return False
