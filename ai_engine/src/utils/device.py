"""Compute device inspection and Kaggle/CUDA runtime helpers."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class DeviceInfo:
    device_str: str
    device_type: str
    gpu_count: int
    gpu_names: tuple[str, ...]
    total_vram_gb: tuple[float, ...]
    is_kaggle: bool
    supports_fp16: bool
    supports_bf16: bool
    recommended_precision: str

    def summary(self) -> str:
        env_label = "Kaggle" if self.is_kaggle else "Local"
        if self.gpu_count == 0:
            return (
                f"[{env_label}] Device: CPU | GPUs: 0 | "
                f"Recommended Precision: {self.recommended_precision}"
            )
        gpus = ", ".join(
            f"{name} ({vram:.2f} GB)"
            for name, vram in zip(self.gpu_names, self.total_vram_gb)
        )
        return (
            f"[{env_label}] Device: {self.device_str} | GPUs ({self.gpu_count}): {gpus} | "
            f"Recommended Precision: {self.recommended_precision}"
        )


def is_kaggle_environment() -> bool:
    """Return True when running inside a Kaggle kernel."""
    return bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) or Path("/kaggle/working").is_dir()


def get_device_info(prefer_cuda: bool = True) -> DeviceInfo:
    """Inspect available compute devices and mixed-precision capabilities."""
    import torch

    is_kaggle = is_kaggle_environment()
    has_cuda = prefer_cuda and torch.cuda.is_available()

    if not has_cuda:
        return DeviceInfo(
            device_str="cpu",
            device_type="cpu",
            gpu_count=0,
            gpu_names=(),
            total_vram_gb=(),
            is_kaggle=is_kaggle,
            supports_fp16=False,
            supports_bf16=False,
            recommended_precision="fp32",
        )

    gpu_count = torch.cuda.device_count()
    gpu_names = tuple(torch.cuda.get_device_name(i) for i in range(gpu_count))
    total_vram_gb = tuple(
        round(torch.cuda.get_device_properties(i).total_memory / (1024**3), 2)
        for i in range(gpu_count)
    )
    supports_bf16 = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    supports_fp16 = True
    recommended = "bf16" if supports_bf16 else "fp16"

    return DeviceInfo(
        device_str="cuda:0",
        device_type="cuda",
        gpu_count=gpu_count,
        gpu_names=gpu_names,
        total_vram_gb=total_vram_gb,
        is_kaggle=is_kaggle,
        supports_fp16=supports_fp16,
        supports_bf16=supports_bf16,
        recommended_precision=recommended,
    )


def get_autocast_dtype(precision: str, device_type: str):
    """Map string precision config (fp32/fp16/bf16) to a torch dtype."""
    import torch

    if device_type != "cuda" or precision == "fp32":
        return torch.float32
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    raise ValueError(f"Unsupported precision: {precision!r}")
