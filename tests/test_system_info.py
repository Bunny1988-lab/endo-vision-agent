"""Unit and hardware tests for PyTorch and GPU diagnostics."""

import pytest
import torch

from apps.backend.system_info import get_compute_diagnostics


@pytest.mark.unit
def test_pytorch_imports_and_diagnostics_shape() -> None:
    """PyTorch imports cleanly and diagnostics report accurate fields."""
    info = get_compute_diagnostics()
    assert info["torch_version"] == torch.__version__
    assert isinstance(info["cuda_available"], bool)
    assert isinstance(info["python_version"], str)
    assert "nvidia_driver" in info
    assert isinstance(info["nvidia_driver"]["gpus"], list)


@pytest.mark.hardware
def test_cuda_device_available_when_supported() -> None:
    """Verify CUDA device query when PyTorch CUDA support is installed."""
    if not torch.cuda.is_available():
        pytest.skip("Installed PyTorch build does not have CUDA enabled")
    assert torch.cuda.device_count() >= 1
    assert len(torch.cuda.get_device_name(0)) > 0
