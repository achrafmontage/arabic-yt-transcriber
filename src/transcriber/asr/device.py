from __future__ import annotations


def cuda_available() -> bool:
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        pass
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def resolve_device(device: str, compute_type: str, cuda: bool | None = None) -> tuple[str, str]:
    """حلّ (device, compute_type): auto ← cuda إن وُجدت، وfloat16 غير صالح على CPU فيصير int8."""
    has_cuda = cuda_available() if cuda is None else cuda
    if device == "auto":
        device = "cuda" if has_cuda else "cpu"
    if device == "cuda" and not has_cuda:
        device = "cpu"
    if device == "cpu" and compute_type in {"float16", "int8_float16"}:
        compute_type = "int8"
    return device, compute_type
