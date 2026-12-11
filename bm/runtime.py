"""Device and mixed-precision setup shared by training and inference."""

import contextlib
from dataclasses import dataclass

import torch


def has_native_bf16(device: torch.device) -> bool:
    # torch.cuda.is_bf16_supported() also reports True on pre-Ampere GPUs (T4, P100),
    # where bf16 is emulated and slow, so check the compute capability instead.
    return device.type == "cuda" and torch.cuda.get_device_capability(device) >= (8, 0)


@dataclass
class Runtime:
    device: torch.device
    dtype: torch.dtype
    autocast: contextlib.AbstractContextManager
    gpu_name: str

    @property
    def needs_grad_scaler(self) -> bool:
        return self.dtype == torch.float16


def setup_runtime(precision: str = "auto") -> Runtime:
    """precision: "auto" (bf16 if native, else fp16), "bf16", "fp16" or "fp32"."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        return Runtime(device, torch.float32, contextlib.nullcontext(), "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if precision == "auto":
        precision = "bf16" if has_native_bf16(device) else "fp16"
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]
    autocast = contextlib.nullcontext() if dtype == torch.float32 else torch.autocast("cuda", dtype=dtype)
    return Runtime(device, dtype, autocast, torch.cuda.get_device_name(device))
