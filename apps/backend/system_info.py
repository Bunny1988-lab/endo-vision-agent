"""Runtime, PyTorch, and GPU hardware diagnostics."""

import platform
import shutil
import subprocess
from typing import Any

import torch


def _query_nvidia_smi() -> dict[str, Any]:
    """Query nvidia-smi for physical GPU driver details if installed."""
    if not shutil.which("nvidia-smi"):
        return {"detected": False, "gpus": [], "error": "nvidia-smi not found"}

    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.free",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        return {"detected": False, "gpus": [], "error": str(exc)}

    if proc.returncode != 0:
        return {
            "detected": False,
            "gpus": [],
            "error": proc.stderr.strip() or f"exit code {proc.returncode}",
        }

    gpus = []
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            gpus.append(
                {
                    "name": parts[0],
                    "driver_version": parts[1],
                    "memory_total": parts[2],
                    "memory_free": parts[3],
                }
            )
    return {"detected": len(gpus) > 0, "gpus": gpus, "error": None}


def get_compute_diagnostics() -> dict[str, Any]:
    """Inspect Python, PyTorch, CUDA, and physical GPU status."""
    cuda_available = bool(torch.cuda.is_available())
    cuda_devices = (
        [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if cuda_available
        else []
    )
    nvidia = _query_nvidia_smi()

    warning = None
    if nvidia["detected"] and not cuda_available:
        warning = (
            "NVIDIA GPU detected by driver, but installed PyTorch build has no CUDA "
            f"support ({torch.__version__})."
        )

    return {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "torch_cuda_version": torch.version.cuda,
        "torch_cuda_devices": cuda_devices,
        "nvidia_driver": nvidia,
        "warning": warning,
    }
