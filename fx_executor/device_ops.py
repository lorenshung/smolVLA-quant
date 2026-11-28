"""Atlas device arithmetic on the GPU, from Chloe Wong's RTL-faithful functional models (GPU ports):

  MXU1      funct_models_ipt.ipt_triton (IPT lane model), K32 ascending, BF16-seeded continuation
  VPU       funct_models_vector.torch_port TritonLanes (vector lane boxes: add/sub chop, mul RNE, LUT unaries,
            32-lane row reduces) and its E4M3 encoder (FP8Pack)

Each function follows the instruction sequence atlascc 3e52f0fd selects for the route, and refuses (DomainError)
exactly where reference_eval (atlas_mlir_native/reference_eval device.py, placed_device.py) refuses: the admitted
operand code ranges of each placed route, the softmax score domain, forbidden E4M3 codes, scales outside +-127.
"""
from __future__ import annotations

import torch

from funct_models_vector.torch_port.vec_torch import bf16_to_e4m3_bits
from funct_models_vector.torch_port.vec_triton import TritonLanes

from .bits import DomainError, bits16, bits32, from_bits16, narrow_rne_words, widen

BF16_ONE = 0x3F80
SOFTMAX_PAD = 0xC200                     # -32: masked lanes and the pad of a partial last tile
SENTINEL_F32 = 0xFF7F0000                 # the masked-score sentinel (BF16 minimum finite, widened)
EXP_RESTORE_RANGE = (-50, 47)             # AQ/exponent_restoration.py:17-19, the direct VPU route


class Device:
    def __init__(self, variant: str = "b97b2f5", strict_exponents: bool = True):
        from funct_models_ipt.ipt_triton.ipt_triton import VARIANTS
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.strict_exponents = strict_exponents
        self.lanes = TritonLanes()
        self.stats: dict[str, int] = {}

    # ------------------------------------------------------------------ helpers
    def count(self, key, n=1):
        self.stats[key] = self.stats.get(key, 0) + int(n)

    def ew(self, op, a, b=None):
        if b is not None and b.shape != a.shape:
            a, b = torch.broadcast_tensors(a, b)
        return self.lanes.ew(op, a.contiguous(), None if b is None else b.contiguous())

    @staticmethod
    def require(ok: torch.Tensor, reason: str):
        if not bool(ok.all()):
            raise DomainError(reason)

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
            return narrow_rne_words(torch.tensor([float(x)], dtype=torch.float32))[0]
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
    def masked_softmax(self, value: torch.Tensor, declared: dict):
        """placed_device._softmax(masked=True) under the declared rowspan80 domain:
        1. tile t_j (32 wide): kept scores, masked lanes and the pad of the last tile = -32 (0xC200); keep_j 1/0
        2. m = vredmax.row(t_0); m = vmaximum(m, vredmax.row(t_j)), j = 1.. left to right
        3. e_j = vmul(vexp(vsub(t_j, m)), keep_j)
        4. s = vredsum.row(e_0); s = vadd(s, vredsum.row(e_j)) left to right (chop)
        5. r = vrecip(s); p_j = vmul(e_j, r)"""
        if declared.get("policy") != "bf16-tiled-masked-row-softmax-zero-neginf-v1" or \
                declared.get("score_domain") != "bf16-row-relative-span80-pad32-v1" or \
                declared.get("exclusion_bits") != SENTINEL_F32:
            raise DomainError(f"unsupported softmax declaration {declared}")
        if value.dtype != torch.float32:
            raise DomainError("masked softmax implemented for F32 scores (the graph's dtype)")
        w = self.operand(value)
        K = w.shape[-1]
        keep = bits32(value) != SENTINEL_F32
        self.require(keep.any(-1), "selected softmax requires a retained key in every row")
        mag, ex = w & 0x7FFF, (w >> 7) & 0xFF
        if K > 1024:
            raise DomainError("rowspan80 softmax requires 1..1024 keys")
        self.require(~(keep & (((mag != 0) & (ex < 8)) | (ex == 255))),
                     "rowspan80 softmax requires finite normal/signed-zero scores")
        nums = widen(w).double()
        hi = torch.where(keep, nums, torch.tensor(float("-inf"), dtype=torch.float64, device=w.device)).amax(-1)
        lo = torch.where(keep, nums, torch.tensor(float("inf"), dtype=torch.float64, device=w.device)).amin(-1)
        self.require((hi >= -32) & (hi <= 48) & (hi - lo <= 80), "rowspan80 softmax row maximum/span leaves declared domain")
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
        self.require(torch.isfinite(off) & (off >= -80) & (off <= 0), "rowspan80 softmax instruction subtraction leaves [-80,0]")
        e = self.ew("mul", self.ew("exp", shifted), maskw)
        sums = self.lanes.row("rsum", e)                            # [..., T]
        s = sums[..., 0].contiguous()
        for j in range(1, T):
            s = self.ew("add", s, sums[..., j])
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
            scale = torch.tensor(int(static_exp), dtype=torch.int32, device=x.device)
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
        codes = bf16_to_e4m3_bits(w, shift.to(torch.int32)).to(torch.uint8)
        return codes, scale.to(torch.int32)

    @staticmethod
    def _scale_exp(mx: torch.Tensor, rule: str):
        """device._scale_exp: frexp exponent - 9 (floor(log2 amax) - 8), +1 under "nc" when amax > 448 * 2^s."""
        _, e = torch.frexp(mx)
        scale = torch.where(mx == 0, torch.zeros_like(e), e - 9).to(torch.int32)
        if rule == "nc":
            limit = torch.ldexp(torch.full_like(mx, 448.0, dtype=torch.float64), scale.to(torch.float64))
            scale = scale + (mx.double() > limit).to(torch.int32)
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
    def codes_check(self, c: torch.Tensor):
        """device._codes: E4M3 subnormal codes and 0x7f / 0xff are refused."""
        if c.dtype != torch.uint8:
            raise DomainError("code operands must be raw uint8")
        ci = c.to(torch.int32)
        e, m = (ci >> 3) & 15, ci & 7
        self.require(~(((e == 0) & (m != 0)) | ((e == 15) & (m == 7))),
                     "graph contains forbidden E4M3 subnormal or reserved codes")

    def ipt(self, a: torch.Tensor, w: torch.Tensor):
        """[..., M, K] x [..., N, K] codes -> [..., M, N] BF16 readout words (batch looped)."""
        from funct_models_ipt.ipt_triton import ipt_bits
        batch = torch.broadcast_shapes(a.shape[:-2], w.shape[:-2])
        a3 = a.expand(*batch, *a.shape[-2:]).reshape(-1, *a.shape[-2:])
        w3 = w.expand(*batch, *w.shape[-2:]).reshape(-1, *w.shape[-2:])
        out = [ipt_bits(a3[i].contiguous(), w3[i].contiguous(), variant=self.variant) for i in range(a3.shape[0])]
        self.count("mxu1_k32_instructions_x32x32",
                   a3.shape[0] * -(-a.shape[-2] // 32) * -(-w.shape[-2] // 32) * -(-a.shape[-1] // 32))
        return torch.stack(out).reshape(*batch, a.shape[-2], w.shape[-2]) & 0xFFFF

    def restore(self, words, lhs_exp, rhs_exp):
        """Exponent restoration (AQ/exponent_restoration.py:309-400): (readout * 2^lhs) * 2^rhs, two BF16 vmuls
        by exact powers of two, row (activation) factor first, then the column (weight) factor."""
        for e in (lhs_exp, rhs_exp):
            bad = (e < EXP_RESTORE_RANGE[0]) | (e > EXP_RESTORE_RANGE[1])
            if bool(bad.any()):
                self.count("exponent_outside_direct_route", bad.sum())
                if self.strict_exponents:
                    raise DomainError("exponent outside [-50, 47]: atlascc takes the scalar fallback or refuses")
        lf = ((lhs_exp + 127) << 7).to(torch.int32)
        rf = ((rhs_exp + 127) << 7).to(torch.int32)
        return self.ew("mul", self.ew("mul", words, lf.expand(words.shape)), rf.expand(words.shape))

    def contraction(self, a, ax, b, bx):
        """device._contraction: a [..., M, K], b [..., N, K] codes; ax over rows, bx over b's rows (columns)."""
        self.codes_check(a)
        self.codes_check(b)
        if a.shape[-1] != b.shape[-1]:
            raise DomainError("contraction requires matching K")
        ax = torch.broadcast_to(ax.to(torch.int64), a.shape[:-1] + (1,))
        bx = torch.broadcast_to(bx.to(torch.int64), b.shape[:-1] + (1,)).transpose(-1, -2)
        words = self.ipt(a, b)
        return self.restore(words, ax, bx)
