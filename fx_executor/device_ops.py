"""Atlas device arithmetic on the GPU, from Chloe Wong's RTL-faithful functional models (GPU ports):

  MXU1      funct_models_ipt.ipt_cuda / ipt_triton (IPT lane model), K32 ascending, BF16-seeded continuation
  VPU       funct_models_vector.torch_port CudaLanes / TritonLanes (vector lane boxes: add/sub chop, mul RNE, LUT
            unaries, 32-lane row reduces) and its E4M3 encoder (FP8Pack)

Kernel backend: "cuda" (NVRTC-compiled CUDA C++, nvrtc_kernels) or "triton", bit-identical (checked exhaustively per
kernel and on whole phases). Chosen per Device: the `backend` argument, else $FX_KERNEL_BACKEND, else DEFAULT_BACKEND.
The Triton modules are imported only when the Triton backend is selected.

Each function follows the instruction sequence atlascc 3e52f0fd selects for the route, and refuses (DomainError)
exactly where reference_eval (atlas_mlir_native/reference_eval device.py, placed_device.py) refuses: the admitted
operand code ranges of each placed route, the softmax score domain, forbidden E4M3 codes, scales outside +-127.
"""
from __future__ import annotations

import os
import sys

import torch

from funct_models_vector.torch_port.vec_torch import bf16_to_e4m3_bits

from .bits import DomainError, bits16, bits32, const, from_bits16, narrow_rne_words, widen

BF16_ONE = 0x3F80
SOFTMAX_PAD = 0xC200                     # -32: masked lanes and the pad of a partial last tile
SENTINEL_F32 = 0xFF7F0000                 # the masked-score sentinel (BF16 minimum finite, widened)
BACKENDS = ("cuda", "triton")
DEFAULT_BACKEND = "cuda"                 # every equality check passed on both (demo-out/cuda-port)


def resolve_backend(backend: str | None = None) -> str:
    b = backend or os.environ.get("FX_KERNEL_BACKEND") or DEFAULT_BACKEND
    if b not in BACKENDS:
        raise ValueError(f"kernel backend {b!r}: one of {BACKENDS}")
    return b


class _Kernels:
    """The three kernel entry points the device arithmetic uses, from one backend."""

    def __init__(self, backend: str):
        self.backend = backend
        if backend == "cuda":
            from funct_models_ipt.ipt_cuda.ipt_cuda import ipt_bits_batched
            from funct_models_vector.torch_port.vec_cuda import CudaLanes, pack_e4m3
            self.lanes, self.pack_e4m3, self.ipt_bits_batched = CudaLanes(), pack_e4m3, ipt_bits_batched
        else:
            from funct_models_ipt.ipt_triton.ipt_triton import ipt_bits_batched
            from funct_models_vector.torch_port.vec_triton import TritonLanes

            from .kernels import pack_e4m3
            self.lanes, self.pack_e4m3, self.ipt_bits_batched = TritonLanes(), pack_e4m3, ipt_bits_batched


def kernel_backend_info(dev: "Device") -> dict:
    """Which kernels a Device ran: its backend and the NVRTC kernel launch counts of this process."""
    from nvrtc_kernels import launch_counts
    return {"backend": dev.backend, "cuda_launches": launch_counts(), "triton_module_loaded": sys.modules.get("triton") is not None}


class Device:
    def __init__(self, variant: str = "b97b2f5", softmax_span: int = 80,
                 guarded_softmax: bool = False, softmax_rowmax: float = 48.0, backend: str | None = None):
        from funct_models_ipt.ipt_cuda.ipt_cuda import VARIANTS        # the same table as ipt_triton.VARIANTS
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.backend = resolve_backend(backend)
        self.kernels = _Kernels(self.backend)
        self.softmax_span = softmax_span          # 80 = atlascc's rowspan80; anything else is DIAGNOSTIC
        self.guarded_softmax = guarded_softmax    # DIAGNOSTIC: atlascc's guarded variant (not the selected route)
        self.softmax_rowmax = float(softmax_rowmax)  # 48 = rowspan80's row-maximum bound; anything else is DIAGNOSTIC
        self.node = None                          # current node id, set by the executor
        self.pending = []
        self._checked = set()
        self.track_relaxed = True                 # off for CUDA-graph capture (tracking reads values on the host)
        self.relaxed: dict[str, list[str]] = {}   # node -> strict guards it needed relaxed (diagnostic runs only)
        self.lanes = self.kernels.lanes
        self.stats: dict[str, int] = {}
        self.span_records = None                  # list: per softmax node (node, max kept span, empty rows,
                                                  # rows over 80) as device scalars; observation only

    # ------------------------------------------------------------------ helpers
    def count(self, key, n=1):
        self.stats[key] = self.stats.get(key, 0) + int(n)

    def ew(self, op, a, b=None):
        if b is not None and b.shape != a.shape:
            a, b = torch.broadcast_tensors(a, b)
        return self.lanes.ew(op, a.contiguous(), None if b is None else b.contiguous())

    defer = False                                 # True: checks are queued and resolved once per phase (flush)

    def require(self, ok: torch.Tensor, reason: str):
        if self.defer:
            self.pending.append((self.node, reason, ok.all()))
        elif not bool(ok.all()):
            raise DomainError(reason)

    def flush(self):
        """Resolve queued checks; return (node, reason) of the earliest failing one, or None."""
        pending, self.pending = getattr(self, "pending", []), []
        if not pending:
            return None
        ok = torch.stack([p[2] for p in pending]).cpu()
        bad = (~ok).nonzero()
        return None if not len(bad) else pending[int(bad[0])][:2]

    # ------------------------------------------------------------------ operand encodings (placed_device.py)
    def operand(self, x) -> torch.Tensor:
        """placed_device._operand: BF16 words as they are, F32 narrowed by RNE (NaN payloads refused)."""
        if isinstance(x, torch.Tensor):
            if x.dtype == torch.bfloat16:
                return bits16(x)
            if x.dtype == torch.float32:
                u = bits32(x)
                self.require((u & 0x7FFFFFFF) <= 0x7F800000, "unqualified source NaN payload in placed-device f32 cast")
                return narrow_rne_words(x)
            raise DomainError("placed-device arithmetic requires BF16 or F32 source operands")
        if isinstance(x, (int, float)) and not isinstance(x, bool):
            return narrow_rne_words(const(float(x), torch.float32, "cuda"))
        raise DomainError("placed-device operand must be a floating tensor or source scalar")

    def bounded(self, w, positive=False, exponential=False):
        """placed_device._bounded: 0 or |code| in [0x2000, 0x5f00] ([0x80, 0x4200] for exp inputs)."""
        mag = w & 0x7FFF
        ok = (mag == 0) | ((mag >= (0x80 if exponential else 0x2000)) & (mag <= (0x4200 if exponential else 0x5F00)))
        if positive:
            ok = ok & (w < 0x8000) & (mag != 0)
        self.require(ok, "placed-device operand leaves the selected BF16 code domain")
        return w

    def normal_result(self, w):
        e = (w >> 7) & 0xFF
        self.require(~(((w & 0x7FFF) != 0) & ((e == 0) | (e == 255))),
                     "placed-device result leaves the finite normal/signed-zero domain")
        return w

    @staticmethod
    def pack(w, dtype):
        """placed_device._pack: BF16 words, widened exactly for an F32 source."""
        t = from_bits16(w)
        return t if dtype == torch.bfloat16 else t.float()

    # ------------------------------------------------------------------ placed pointwise (pointwise / pointwise_math)
    def pointwise(self, op, operands):
        """placed_device._pointwise: bounded operands, one VPU sequence, finite normal result."""
        operands = [self.bounded(w, positive=(op == "div" and i == 1)) for i, w in enumerate(operands)]
        operands = list(torch.broadcast_tensors(*operands)) if len(operands) > 1 else operands
        if op in ("add", "sub", "mul"):
            r = self.ew(op, *operands)
        elif op == "div":                                    # vmul(a, vrecip(b)): no divide on the VPU
            r = self.ew("mul", operands[0], self.ew("rcp", operands[1]))
        elif op == "rsqrt":                                  # rsqrt_bf16_lut: vsqrt then vrecip
            self.bounded(operands[0], positive=True)
            r = self.ew("rcp", self.ew("sqrt", operands[0]))
        elif op in ("sqrt", "reciprocal"):
            self.bounded(operands[0], positive=True)
            r = self.ew("sqrt" if op == "sqrt" else "rcp", operands[0])
        else:
            raise ValueError(op)
        return self.normal_result(r)

    def silu(self, w):
        """silu_bf16_lut as reference_eval evaluates it: e = vexp(-x) (sign flip), d = vadd(1, e) (FP32 then
        chop), y = vmul(x, vrecip(d)), with the route's operand domains on x, -x, the add and the divide."""
        self.bounded(w)
        e = self.ew("exp", self.bounded(w ^ 0x8000, exponential=True))
        d = self.pointwise("add", [torch.full_like(e, BF16_ONE), e])
        return self.pointwise("div", [w, d])

    GELU_DOMAIN = ((0, 0), (0x2F80, 0x4F80), (0x8000, 0x8000), (0xAF80, 0xCF80))

    def gelu_tanh(self, w):
        """atlascc GeluTiling (gelu.py:105-126), f32-to-bf16-bounded-tanh-gelu-cube-chop-v1:
        cube = vcube(x); s = vadd(x, vmul(cube, 0x3D37)); t = vtanh(vmul(s, 0x3F4C));
        y = vmul(vmul(x, 0x3F00), vadd(0x3F80, t)); input |x| in [2^-32, 2^32] or signed zero."""
        ok = torch.zeros_like(w, dtype=torch.bool)
        for lo, hi in self.GELU_DOMAIN:
            ok |= (w >= lo) & (w <= hi)
        self.require(ok, "GELU operand leaves the selected BF16 code domain")
        c = lambda code: torch.full_like(w, code)  # noqa: E731
        inner = self.ew("mul", self.ew("add", w, self.ew("mul", self.ew("cube", w), c(0x3D37))), c(0x3F4C))
        y = self.ew("mul", self.ew("mul", w, c(0x3F00)), self.ew("add", c(BF16_ONE), self.ew("tanh", inner)))
        return self.normal_result(y)

    # ------------------------------------------------------------------ reductions (reduction route)
    def reduction_operand(self, w):
        w = self.bounded(w).clone()
        w[w == 0x8000] = 0                                   # -0 -> +0 (canonicalize_negative_zero)
        return w

    def tiled_row_sum(self, w):
        """bf16-adjacent-fp32-tree-rne-seeded-tile-sum-ltr-chop-v1: per 32-lane tile vredsum.row (FP32 adjacent
        pair tree, RNE to BF16), then vadd (FP32, chop) into a BF16 accumulator seeded with +0, left to right."""
        K = w.shape[-1]
        pad = (-K) % 32
        if pad:
            w = torch.cat([w, torch.zeros(*w.shape[:-1], pad, dtype=w.dtype, device=w.device)], -1)
        partial = self.lanes.row("rsum", w.contiguous())          # [..., T]
        total = torch.zeros(w.shape[:-1], dtype=torch.int32, device=w.device)
        for j in range(partial.shape[-1]):
            total = self.ew("add", total, partial[..., j])
        return total

    # ------------------------------------------------------------------ masked row softmax (masked_softmax route)
    def masked_softmax(self, value: torch.Tensor, declared: dict, masked: bool = True):
        """placed_device._softmax(masked=True) under the declared rowspan80 domain:
        1. tile t_j (32 wide): kept scores, masked lanes and the pad of the last tile = -32 (0xC200); keep_j 1/0
        2. m = vredmax.row(t_0); m = vmaximum(m, vredmax.row(t_j)), j = 1.. left to right
        3. e_j = vmul(vexp(vsub(t_j, m)), keep_j)
        4. s = vredsum.row(e_0); s = vadd(s, vredsum.row(e_j)) left to right (chop)
        5. r = vrecip(s); p_j = vmul(e_j, r)"""
        policy = ("bf16-tiled-masked-row-softmax-zero-neginf-v1" if masked
                  else "bf16-tiled-row-softmax-ltr-fp32-rne-chop-rcp-lut-v1")
        if declared.get("policy") != policy or declared.get("score_domain") != "bf16-row-relative-span80-pad32-v1" \
                or (masked and declared.get("exclusion_bits") != SENTINEL_F32):
            raise DomainError(f"unsupported softmax declaration {declared}")
        if value.dtype != torch.float32:
            raise DomainError("masked softmax implemented for F32 scores (the graph's dtype)")
        w = self.operand(value)
        K = w.shape[-1]
        keep = bits32(value) != SENTINEL_F32 if masked else torch.ones(w.shape, dtype=torch.bool, device=w.device)
        nonempty = keep.any(-1)
        if not self.guarded_softmax:
            self.require(nonempty, "selected softmax requires a retained key in every row")
        elif self.track_relaxed and not bool(nonempty.all()):
            self.relaxed.setdefault(self.node, []).append(f"guarded: {int((~nonempty).sum())} empty rows")
        mag, ex = w & 0x7FFF, (w >> 7) & 0xFF
        if K > 1024:
            raise DomainError("rowspan80 softmax requires 1..1024 keys")
        self.require(~(keep & (((mag != 0) & (ex < 8)) | (ex == 255))),
                     "rowspan80 softmax requires finite normal/signed-zero scores")
        nums = widen(w).double()
        hi = torch.where(keep, nums, float("-inf")).amax(-1)
        lo = torch.where(keep, nums, float("inf")).amin(-1)
        if self.span_records is not None:     # observation only (device scalars, CUDA-graph safe); no effect on values
            span = (hi - lo).masked_fill(~nonempty, float("-inf"))
            self.span_records.append((self.node, span.amax(), (~nonempty).sum(), (span > 80).sum(),
                                      hi.masked_fill(~nonempty, float("-inf")).amax(),
                                      hi.masked_fill(~nonempty, float("inf")).amin(), (nonempty & (hi > 48)).sum()))
        if self.softmax_span != 80 and self.track_relaxed and not bool((~nonempty | (hi - lo <= 80)).all()):
            self.relaxed.setdefault(self.node, []).append(
                f"span: {int((nonempty & (hi - lo > 80)).sum())} rows over 80 (max {float((hi - lo)[nonempty].max())})")
        if self.softmax_rowmax != 48 and self.track_relaxed and not bool((~nonempty | (hi <= 48)).all()):
            self.relaxed.setdefault(self.node, []).append(
                f"rowmax: {int((nonempty & (hi > 48)).sum())} rows over 48 (max {float(hi[nonempty].max())})")
        self.require(~nonempty | ((hi >= -32) & (hi <= self.softmax_rowmax) & (hi - lo <= self.softmax_span)), "rowspan80 softmax row maximum/span leaves declared domain")
        pad = (-K) % 32
        T = (K + pad) // 32
        tile = torch.where(keep, w, SOFTMAX_PAD)
        maskw = torch.where(keep, BF16_ONE, 0).to(torch.int32)
        if pad:
            tile = torch.cat([tile, torch.full((*w.shape[:-1], pad), SOFTMAX_PAD, dtype=torch.int32, device=w.device)], -1)
            maskw = torch.cat([maskw, torch.zeros(*w.shape[:-1], pad, dtype=torch.int32, device=w.device)], -1)
        tile, maskw = tile.contiguous(), maskw.contiguous()
        maxima = self.lanes.row("rmax", tile)                       # [..., T]
        m = maxima[..., 0].contiguous()
        for j in range(1, T):
            m = self.ew("pairmax", m, maxima[..., j])
        mb = m.unsqueeze(-1).expand(*m.shape, K + pad)
        shifted = self.ew("sub", tile, mb)
        off = widen(shifted)
        self.require(torch.isfinite(off) & (off >= -self.softmax_span) & (off <= 0), "rowspan80 softmax instruction subtraction leaves [-80,0]")
        e = self.ew("exp", shifted)
        if masked or pad:          # the plain route multiplies only a partial last tile by its column mask
            e = self.ew("mul", e, maskw)
        sums = self.lanes.row("rsum", e)                            # [..., T]
        s = sums[..., 0].contiguous()
        for j in range(1, T):
            s = self.ew("add", s, sums[..., j])
        if self.guarded_softmax:              # tiled_softmax.py:240-248: vmaximum(s, 1) before vrecip
            s = self.ew("pairmax", s, torch.full_like(s, BF16_ONE))
        r = self.ew("rcp", s)
        p = self.ew("mul", e, r.unsqueeze(-1).expand(*r.shape, K + pad))
        return self.pack(p[..., :K].contiguous(), value.dtype)

    # ------------------------------------------------------------------ activation quantizer (PACK or host C)
    def quantize_act(self, x, mode, reduce, rule, static_exp, rows=32):
        """device.quantize_act / host static_quantize / dynamic_quantize (identical bytes): BF16 input words (F32
        rounded RNE first), the power-of-two exponent (static, or from the group amax), refused outside +-127,
        then FP8Pack with scale byte exp + 127 (Chloe's E4M3 encoder)."""
        if mode not in ("dynamic", "static") or reduce not in ("tensor", "token", "head", "block", "head_block") \
                or rule not in ("ref", "nc") or (mode == "static") != (static_exp is not None):
            raise DomainError("unsupported activation quantizer arguments")
        if x.dtype == torch.bfloat16:
            w = bits16(x)
        elif x.dtype == torch.float32:
            w = torch.where(torch.isnan(x), 0x7FC0, narrow_rne_words(x))
        else:
            raise DomainError("activation quantizer requires BF16 or F32 source bytes")
        if mode == "static":
            if not -127 <= int(static_exp) <= 127:
                raise DomainError("activation exponent has no exact supported E8M0 scale")
            scale = const(int(static_exp), torch.int32, x.device)
            shift = scale
        else:
            vals = widen(w)
            mag = vals.abs()
            mag = torch.where(torch.isfinite(mag), mag, torch.zeros_like(mag))
            if reduce in ("block", "head_block"):
                scale = self._group_exp(mag, rows, rule, flat=(reduce == "block"))
            else:
                dims = {"tensor": None, "token": (-1,), "head": (-2, -1)}[reduce]
                mx = mag.amax() if dims is None else mag.amax(dim=dims, keepdim=True)
                scale = self._scale_exp(mx, rule)
            self.require((scale >= -127) & (scale <= 127), "activation exponent has no exact supported E8M0 scale")
            shift = scale
        codes = self.kernels.pack_e4m3(w, shift.to(torch.int32))   # Chloe's FP8Pack helper (vec_triton._e4m3)
        return codes, scale.to(torch.int32)

    @staticmethod
    def _scale_exp(mx: torch.Tensor, rule: str):
        """device._scale_exp: frexp exponent - 9 (floor(log2 amax) - 8), +1 under "nc" when amax > 448 * 2^s.
        With amax = f * 2^e (frexp, f in [0.5, 1); exact) and s = e - 9, 448 * 2^s = 0.875 * 2^e, so the nc test is
        f > 0.875 exactly (amax = 0: f = 0, no bump, as 0 > 448). torch.ldexp on a CUDA float64 tensor is not exact
        on this GPU (448 * 2^-4 = 27.999999999999996), which bumped 1.75 * 2^k maxima (tests/test_quantize_scale.py)."""
        f, e = torch.frexp(mx)
        scale = torch.where(mx == 0, torch.zeros_like(e), e - 9).to(torch.int32)
        if rule == "nc":
            scale = scale + (f > 0.875).to(torch.int32)
        return scale

    def _group_exp(self, mag, rows, rule, flat):
        lead = mag.shape[:-2] if not flat else ()
        m2 = mag.reshape(-1, mag.shape[-1]) if flat else mag
        M = m2.shape[-2]
        out = []
        for start in range(0, M, rows):
            out.append(self._scale_exp(m2[..., start:start + rows, :].amax(dim=(-2, -1), keepdim=True), rule)
                       .expand(*m2.shape[:-2], min(rows, M - start), 1))
        scale = torch.cat(out, -2)
        return scale.reshape(*mag.shape[:-1], 1) if flat else scale

    # ------------------------------------------------------------------ MXU1 contractions (already_quantized)
    def codes_check(self, c: torch.Tensor, constant=False):
        """device._codes: E4M3 subnormal codes and 0x7f / 0xff are refused. Constant (weight) tensors are checked
        once per storage."""
        if c.dtype != torch.uint8:
            raise DomainError("code operands must be raw uint8")
        key = (c.data_ptr(), tuple(c.shape), c._version)
        if constant and key in self._checked:
            return
        if constant:
            self._checked.add(key)
        ci = c.to(torch.int32)
        e, m = (ci >> 3) & 15, ci & 7
        self.require(~(((e == 0) & (m != 0)) | ((e == 15) & (m == 7))),
                     "graph contains forbidden E4M3 subnormal or reserved codes")

    def ipt(self, a: torch.Tensor, w: torch.Tensor):
        """[..., M, K] x [..., N, K] codes -> [..., M, N] BF16 readout words (batch looped)."""
        batch = torch.broadcast_shapes(a.shape[:-2], w.shape[:-2])
        a3 = a.expand(*batch, *a.shape[-2:]).reshape(-1, *a.shape[-2:])
        w3 = w.expand(*batch, *w.shape[-2:]).reshape(-1, *w.shape[-2:])
        out = self.kernels.ipt_bits_batched(a3, w3, variant=self.variant)
        self.count("mxu1_k32_instructions_x32x32",
                   a3.shape[0] * -(-a.shape[-2] // 32) * -(-w.shape[-2] // 32) * -(-a.shape[-1] // 32))
        return out.reshape(*batch, a.shape[-2], w.shape[-2]) & 0xFFFF

    @staticmethod
    def pow2_bf16(e: torch.Tensor) -> torch.Tensor:
        """BF16 word of 2^e as reference_eval's readout_bf16 forms it: bf16_bits(np.ldexp(float32(1), clip(e, -1000,
        1000))), i.e. float32 2^e (inf from 128, subnormal down to 2^-149, 0 below by RNE) rounded RNE to BF16:
        e >= 128 -> +inf, [-126, 127] -> normal, [-133, -127] -> subnormal 1 << (e + 133), <= -134 -> +0."""
        e = e.clamp(-1000, 1000)
        sub = torch.ones_like(e) << (e + 133).clamp(0, 6)
        return torch.where(e >= 128, 0x7F80, torch.where(e >= -126, (e + 127) << 7,
                                                         torch.where(e >= -133, sub, 0))).to(torch.int32)

    def restore(self, words, lhs_exp, rhs_exp):
        """Exponent restoration as atlascc reference_eval's device._contraction evaluates it for every exponent:
        readout_bf16(acc, lhs + rhs) = vmul(readout, BF16(2^(lhs + rhs))), one BF16 multiply (RNE, HardFloat NaN).
        atlascc's program does two vmuls, (readout * 2^lhs) * 2^rhs, for factors in [-50, 47] (exponent_restoration
        fast_factor_range; [-18, 15] under an epilogue precision) and a scalar path otherwise; reference_eval models
        both as this single multiply. On every readout the IPT can produce (zero, or |readout| in [2^-36, 2^32)) the
        two forms agree for factors in [-50, 47]; this one is bit-exact to reference_eval on all words and exponents."""
        e = lhs_exp.to(torch.int64) + rhs_exp.to(torch.int64)
        return self.ew("mul", words, self.pow2_bf16(e).expand(words.shape))

    def contraction(self, a, ax, b, bx, b_constant=False):
        """device._contraction: a [..., M, K], b [..., N, K] codes; ax over rows, bx over b's rows (columns)."""
        self.codes_check(a)
        self.codes_check(b, constant=b_constant)
        if a.shape[-1] != b.shape[-1]:
            raise DomainError("contraction requires matching K")
        ax = torch.broadcast_to(ax.to(torch.int64), a.shape[:-1] + (1,))
        bx = torch.broadcast_to(bx.to(torch.int64), b.shape[:-1] + (1,)).transpose(-1, -2)
        words = self.ipt(a, b)
        return self.restore(words, ax, bx)
