"""Operand quantization as on the hardware: vpack (FP8Pack) only sees BF16, so round to BF16 (RNE) and look the byte up
in a table built from the bit-exact FP8Pack model (funct_models_vector.fp8_e4m3.bf16_to_e4m3_byte at shift 0)."""
import numpy as np
import torch

_LUT = None


def _lut():
    global _LUT
    if _LUT is None:
        from funct_models_vector.fp8_e4m3 import bf16_to_e4m3_byte

        _LUT = np.array([bf16_to_e4m3_byte(b, 0) for b in range(65536)], dtype=np.uint8)
    return _LUT


def float_to_e4m3_bytes_np(x: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(torch.bfloat16)
    return _lut()[t.view(torch.int16).numpy().astype(np.int64) & 0xFFFF].reshape(x.shape)


def float_to_e4m3_bytes_torch(x: torch.Tensor) -> torch.Tensor:
    return torch.from_numpy(float_to_e4m3_bytes_np(x.detach().float().cpu().numpy())).to(x.device)
