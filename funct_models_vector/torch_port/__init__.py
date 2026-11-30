"""GPU ports of the vector-engine functional model (funct_models_vector).

  TorchLanes                 bit-level VectorEngineModel.execute in torch (any device)
  TorchVectorRTLFunctions    drop-in for VectorRTLFunctions in torch
  TritonLanes, TritonVectorRTLFunctions   the same on Triton kernels (CUDA), imported lazily
  CudaLanes, CudaVectorRTLFunctions       the same on CUDA C++ kernels (NVRTC, vec_cuda.cu), imported lazily

All are bit-exact with the Python lane boxes; see README.md in this directory.
"""
from .vec_torch import TorchLanes, TorchVectorRTLFunctions  # noqa: F401


def make_vector_functional_model(name: str = "vector_triton", num_lanes: int = 16):
    """Vector functional model by name, for patch_vector_ops(functional_model=...):
    "vector" (the Python lane boxes), "vector_torch", "vector_triton" / "vector_cuda" (CUDA
    tensors; the torch port for CPU tensors)."""
    if name == "vector":
        from funct_models_vector.vector_rtl_forward import VectorRTLFunctions
        return VectorRTLFunctions(num_lanes)
    if name == "vector_torch":
        return TorchVectorRTLFunctions(num_lanes)
    if name == "vector_triton":
        from .vec_triton import TritonVectorRTLFunctions
        return TritonVectorRTLFunctions(num_lanes)
    if name == "vector_cuda":
        from .vec_cuda import CudaVectorRTLFunctions
        return CudaVectorRTLFunctions(num_lanes)
    raise ValueError(f"unknown vector functional model {name!r}")


def __getattr__(name):
    if name in ("TritonLanes", "TritonVectorRTLFunctions"):
        from . import vec_triton
        return getattr(vec_triton, name)
    if name in ("CudaLanes", "CudaVectorRTLFunctions"):
        from . import vec_cuda
        return getattr(vec_cuda, name)
    raise AttributeError(name)
