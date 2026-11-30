"""CUDA C++ kernels compiled at runtime with NVRTC and launched through the CUDA driver API (ctypes).

Why NVRTC: the GPUs are sm_120 (RTX PRO 6000 Blackwell). The system nvcc is CUDA 12.6, which cannot target sm_120;
torch 2.11.0+cu128 ships NVRTC 12.8 (pip package nvidia-cuda-nvrtc-cu12), which compiles straight to an sm_120
CUBIN. No nvcc, no host compiler, no extension build: a module is CUDA source text, compiled once per (source,
options, architecture) and cached on disk as a CUBIN.

Arithmetic options are pinned: -fmad=false (no a*b+c contraction into FMA; Triton's enable_fp_fusion=False),
-ftz=false (FP32 subnormals kept), -prec-div=true -prec-sqrt=true, never fast math.

Launches go to torch.cuda.current_stream(), so they are captured by torch.cuda.graph like any torch kernel. Modules
load on first use (outside a capture: PhaseRunner's warm-up runs do the first calls).

    mod = Module(SOURCE, "name")
    mod("kernel_name")(grid, block, [tensor, I32(n), I64(stride), ...])

Arguments: torch tensors (device pointer), I32 / I64 / U32 / F32 wrappers, or plain Python ints (int32; out of
range raises). The kernel signature must match exactly.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import threading
from pathlib import Path

import torch

OPTIONS = ("-std=c++17", "-fmad=false", "-ftz=false", "-prec-div=true", "-prec-sqrt=true", "-default-device")

_lock = threading.Lock()
_nvrtc = None
_cuda = None


def _load_nvrtc():
    global _nvrtc
    if _nvrtc is None:
        path = os.environ.get("NVRTC_LIBRARY")
        if not path:
            try:
                import nvidia.cuda_nvrtc as m
                path = str(Path(list(m.__path__)[0]) / "lib" / "libnvrtc.so.12")
            except ImportError:
                path = "libnvrtc.so.12"
        lib = ctypes.CDLL(path)
        lib.nvrtcGetErrorString.restype = ctypes.c_char_p
        _nvrtc = lib
    return _nvrtc


def _load_cuda():
    global _cuda
    if _cuda is None:
        lib = ctypes.CDLL("libcuda.so.1")
        lib.cuGetErrorString.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        lib.cuLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [ctypes.c_void_p] * 3
        _cuda = lib
    return _cuda


def _check_cu(r, what):
    if r != 0:
        s = ctypes.c_char_p()
        _load_cuda().cuGetErrorString(r, ctypes.byref(s))
        raise RuntimeError(f"{what}: CUDA driver error {r} ({s.value.decode() if s.value else '?'})")


def nvrtc_version():
    lib = _load_nvrtc()
    a, b = ctypes.c_int(), ctypes.c_int()
    lib.nvrtcVersion(ctypes.byref(a), ctypes.byref(b))
    return a.value, b.value


def compile_cubin(source: str, name: str, arch: str, options=OPTIONS) -> bytes:
    """NVRTC: CUDA source -> CUBIN for `arch` (e.g. "sm_120"). Raises with the compile log on failure."""
    lib = _load_nvrtc()
    prog = ctypes.c_void_p()
    r = lib.nvrtcCreateProgram(ctypes.byref(prog), source.encode(), f"{name}.cu".encode(), 0, None, None)
    if r:
        raise RuntimeError(f"nvrtcCreateProgram: {lib.nvrtcGetErrorString(r).decode()}")
    try:
        opts = [f"--gpu-architecture={arch}".encode(), *(o.encode() for o in options)]
        arr = (ctypes.c_char_p * len(opts))(*opts)
        r = lib.nvrtcCompileProgram(prog, len(opts), arr)
        n = ctypes.c_size_t()
        lib.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
        log = ctypes.create_string_buffer(n.value)
        lib.nvrtcGetProgramLog(prog, log)
        if r:
            raise RuntimeError(f"NVRTC compile of {name} failed: {lib.nvrtcGetErrorString(r).decode()}\n"
                               f"{log.value.decode(errors='replace')}")
        lib.nvrtcGetCUBINSize(prog, ctypes.byref(n))
        buf = ctypes.create_string_buffer(n.value)
        r = lib.nvrtcGetCUBIN(prog, buf)
        if r:
            raise RuntimeError(f"nvrtcGetCUBIN: {lib.nvrtcGetErrorString(r).decode()}")
        return buf.raw
    finally:
        lib.nvrtcDestroyProgram(ctypes.byref(prog))


def _cache_dir() -> Path:
    return Path(os.environ.get("NVRTC_KERNEL_CACHE", Path.home() / ".cache" / "smolvla_quant" / "nvrtc"))


class I32(ctypes.c_int32):
    pass


class I64(ctypes.c_int64):
    pass


class U32(ctypes.c_uint32):
    pass


class F32(ctypes.c_float):
    pass


def _arg(x):
    if isinstance(x, torch.Tensor):
        if not x.is_cuda:
            raise ValueError("kernel tensor arguments must be CUDA tensors")
        return ctypes.c_void_p(x.data_ptr())
    if isinstance(x, ctypes._SimpleCData):
        return x
    if isinstance(x, bool) or not isinstance(x, int):
        raise TypeError(f"unsupported kernel argument {type(x).__name__}; wrap scalars in I32/I64/U32/F32")
    if not -(1 << 31) <= x < (1 << 31):
        raise OverflowError(f"int argument {x} does not fit int32; pass I64(...)")
    return ctypes.c_int32(x)


class Kernel:
    def __init__(self, func, ctx, name, device):
        self.func, self.ctx, self.name, self.device = func, ctx, name, device
        self.launches = 0

    def __call__(self, grid, block, args, shared: int = 0, stream=None):
        grid = tuple(grid) + (1,) * (3 - len(grid))
        block = tuple(block) + (1,) * (3 - len(block))
        if min(grid) <= 0:
            return
        vals = [_arg(a) for a in args]
        ptrs = (ctypes.c_void_p * max(len(vals), 1))(*[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in vals])
        cu = _load_cuda()
        cur = ctypes.c_void_p()
        cu.cuCtxGetCurrent(ctypes.byref(cur))
        if cur.value != self.ctx.value:
            _check_cu(cu.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")
        s = (stream or torch.cuda.current_stream(self.device)).cuda_stream
        _check_cu(cu.cuLaunchKernel(self.func, grid[0], grid[1], grid[2], block[0], block[1], block[2], shared,
                                    ctypes.c_void_p(s), ptrs, None), f"launch {self.name}")
        self.launches += 1


class Module:
    """One CUDA source; compiled per device architecture on first use and loaded per device."""

    registry: list["Module"] = []

    def __init__(self, source: str, name: str, options=OPTIONS):
        self.source, self.name, self.options = source, name, tuple(options)
        self._loaded: dict[int, tuple] = {}       # device index -> (ctx, CUmodule)
        self._kernels: dict[tuple, Kernel] = {}
        Module.registry.append(self)

    def cubin(self, arch: str) -> bytes:
        key = hashlib.sha256("\0".join([self.source, arch, *self.options, repr(nvrtc_version())]).encode()).hexdigest()
        path = _cache_dir() / f"{self.name}-{arch}-{key[:24]}.cubin"
        if path.exists():
            return path.read_bytes()
        data = compile_cubin(self.source, self.name, arch, self.options)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".tmp{os.getpid()}")
            tmp.write_bytes(data)
            tmp.replace(path)
        except OSError:
            pass
        return data

    def _module(self, device: int):
        got = self._loaded.get(device)
        if got is not None:
            return got
        with _lock:
            got = self._loaded.get(device)
            if got is not None:
                return got
            torch.cuda.init()
            major, minor = torch.cuda.get_device_capability(device)
            data = self.cubin(f"sm_{major}{minor}")
            cu = _load_cuda()
            _check_cu(cu.cuInit(0), "cuInit")
            dev = ctypes.c_int()
            _check_cu(cu.cuDeviceGet(ctypes.byref(dev), device), "cuDeviceGet")
            ctx = ctypes.c_void_p()
            _check_cu(cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), "cuDevicePrimaryCtxRetain")
            prev = ctypes.c_void_p()
            cu.cuCtxGetCurrent(ctypes.byref(prev))
            _check_cu(cu.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
            mod = ctypes.c_void_p()
            _check_cu(cu.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(data)), f"cuModuleLoadData {self.name}")
            if prev.value and prev.value != ctx.value:
                cu.cuCtxSetCurrent(prev)
            got = self._loaded[device] = (ctx, mod)
            return got

    def __call__(self, kernel: str, device: int | None = None) -> Kernel:
        device = torch.cuda.current_device() if device is None else int(device)
        k = self._kernels.get((kernel, device))
        if k is None:
            ctx, mod = self._module(device)
            f = ctypes.c_void_p()
            _check_cu(_load_cuda().cuModuleGetFunction(ctypes.byref(f), mod, kernel.encode()),
                      f"cuModuleGetFunction {self.name}.{kernel}")
            k = self._kernels[(kernel, device)] = Kernel(f, ctx, f"{self.name}.{kernel}", device)
        return k

    def launches(self) -> dict[str, int]:
        return {k.name: k.launches for k in self._kernels.values() if k.launches}


def launch_counts() -> dict[str, int]:
    """Kernel launches so far, every module (evidence of which backend actually ran)."""
    out: dict[str, int] = {}
    for m in Module.registry:
        for k, v in m.launches().items():
            out[k] = out.get(k, 0) + v
    return out
