"""Walk a SmolVLA phase graph node by node, computing each node the way the Atlas chip does under atlascc's plan.

Inputs (one-off per bundle, made by fx_executor/refeval under the atlasc install):
  capture/      atlasc deploy's capture of the FX bundle: frontend-trace.json (the FX graph as atlascc sees it),
                weights.safetensors, inputs.npz
  routes.json   per node, the placement and route reference_eval derives from atlascc's selected plan
                (run_ref.py), including the host/device splits it composes

Dispatch mirrors reference_eval's evaluator._call: atlas contractions -> MXU1 IPT kernel + exponent restoration;
quantize_act -> FP8 pack (VPU PACK and host C give the same bytes); device routes -> VPU instruction sequences on
Chloe's lane models; host routes -> IEEE f32/BF16 eager torch; layout -> torch views/copies.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from . import host_ops as H
from . import host_math_cc as HM
from .bits import DomainError, bits16, bits32, from_bits16, from_numpy_raw, narrow_rne_words, tdtype
from .device_ops import Device
from .functionalize import functionalize

QLINEAR, QCONV, QK, PV, QACT = ("atlas.qlinear.default", "atlas.qconv2d.default", "atlas.qk_matmul.default",
                                "atlas.pv_matmul.default", "atlas.quantize_act.default")
BINARY = {f"aten.{op}.{ov}": op for op in ("add", "sub", "mul", "div", "eq", "ne", "lt", "le", "gt", "ge")
          for ov in ("Tensor", "Scalar")}
BINARY.update({"aten.maximum.default": "maximum", "aten.minimum.default": "minimum", "aten.pow.Tensor_Scalar": "pow"})
SOFTMAX = {"aten.softmax.int", "aten._softmax.default"}


class NodeError(RuntimeError):
    def __init__(self, node_id, target, cause):
        self.node_id, self.target, self.cause = node_id, target, cause
        super().__init__(f"node {node_id} ({target}): {type(cause).__name__}: {cause}")


def load_graph(capture: Path):
    trace = json.loads((capture / "frontend-trace.json").read_text())
    nodes, record = functionalize(trace["graphs"]["quantized"]["nodes"])
    return nodes, record


def load_constants(capture: Path, device):
    """weights.safetensors raw storage -> tensors, no dtype casts."""
    from safetensors import safe_open
    out = {}
    with safe_open(str(capture / "weights.safetensors"), "pt", device="cpu") as f:
        for k in f.keys():
            out[k] = f.get_tensor(k).to(device)
    return out


def load_inputs(capture: Path, nodes, device, supplied: Path | None = None):
    users = [n for n in nodes if n["op"] == "placeholder" and n.get("input_kind") == "USER_INPUT"]
    arrays = np.load(supplied or capture / "inputs.npz")
    name = (lambda i: f"input_{i:03d}") if supplied else (lambda i: f"in{i}")
    out = {}
    for i, n in enumerate(users):
        raw = np.ascontiguousarray(arrays[name(i)])
        dt = n["results"][0]["dtype"]
        if dt == "bfloat16":
            if raw.dtype == np.float32 and not np.any(raw.view(np.uint32) & 0xFFFF):
                raw = (raw.view(np.uint32) >> 16).astype(np.uint16)
            if raw.dtype != np.uint16:
                raise ValueError("BF16 input does not contain exact words")
            out[n["id"]] = from_numpy_raw(raw, "bf16", device)
        elif dt == "float32":
            out[n["id"]] = from_numpy_raw(raw.view(np.uint32), "f32", device)
        else:
            out[n["id"]] = torch.from_numpy(raw).to(device)
        if list(out[n["id"]].shape) != n["results"][0]["shape"]:
            raise ValueError("input shape differs")
    return out


def _resolve(v, env):
    if isinstance(v, dict):
        if "node_id" in v or "value_id" in v:
            return env[v.get("value_id", v.get("node_id"))] if v.get("value_id") in env else env[v["node_id"]]
        if v.get("kind") in ("dtype", "device", "layout", "memory_format"):
            return v["value"]
        return {k: _resolve(x, env) for k, x in v.items()}
    if isinstance(v, list):
        return [_resolve(x, env) for x in v]
    return v


def _args(args, kwargs, names, defaults=None):
    defaults = defaults or {}
    vals = dict(zip(names, args))
    vals.update(kwargs)
    return [vals[n] if n in vals else defaults[n] for n in names]


class Executor:
    def __init__(self, capture: Path, routes: Path | dict, device="cuda", variant="b97b2f5", strict_exponents=True,
                 softmax_span=80, guarded_softmax=False, softmax_rowmax=48.0, program="3e52f0fd", backend=None):
        self.program = program                    # "cc1128": atlascc-20261128's selected program (host f32 ops)
        self.capture = Path(capture)
        self.device = torch.device(device)
        self.nodes, self.frecord = load_graph(self.capture)
        self.routes = json.loads(Path(routes).read_text()) if not isinstance(routes, dict) else routes
        self.dev = Device(variant=variant, strict_exponents=strict_exponents, softmax_span=softmax_span,
                          guarded_softmax=guarded_softmax, softmax_rowmax=softmax_rowmax, backend=backend)
        self.constants = None

    # ------------------------------------------------------------------ inputs
    def placeholder(self, node, inputs):
        if node.get("input_kind") == "USER_INPUT":
            return inputs[node["id"]]
        if self.constants is None:
            self.constants = load_constants(self.capture, self.device)
        for key in (node.get("input_target"), node.get("target"), node.get("id")):
            if key is not None and key in self.constants:
                return self.constants[key]
        raise KeyError(f"missing constant for {node['id']}")

    # ------------------------------------------------------------------ one node
    @property
    def diagnostic(self):
        """Non-default domain relaxations in effect (empty: strict, atlascc's admitted domains)."""
        d = {}
        if self.dev.softmax_span != 80:
            d["softmax_span"] = self.dev.softmax_span
        if self.dev.guarded_softmax:
            d["guarded_softmax"] = True
        if self.dev.softmax_rowmax != 48:
            d["softmax_rowmax"] = self.dev.softmax_rowmax
        if not self.dev.strict_exponents:
            d["exponent_range_unchecked"] = True
        return d

    def downstream(self, seeds):
        """Nodes whose value depends on any seed node (the seeds included)."""
        from .functionalize import _refs
        hit = set(seeds)
        owner = {r["id"]: n["id"] for n in self.nodes for r in n.get("results", []) if "id" in r}
        for n in self.nodes:
            if n["id"] in hit:
                continue
            if any(owner.get(r, r) in hit for r in _refs([n.get("args"), n.get("kwargs")], [])):
                hit.add(n["id"])
        return hit

    def call(self, node, args, kwargs):
        t = node["target"]
        self.dev.node = node["id"]
        route = self.routes.get(node["id"], {})
        if "error" in route:
            raise DomainError("reference decisions refuse this node: " + route["error"])
        split = route.get("split")
        routes = route.get("selected_routes") or []
        execution = route.get("execution")
        if self.program == "cc1128":
            hit = self.cc1128(t, args, kwargs, routes, execution, route)
            if hit is not NotImplemented:
                return hit
        if split == "aten.mean.dim":
            return self.mean_split(args, kwargs)
        if split == "aten.mul.Tensor":
            return H.binary("mul", args[0], args[1])
        if split == "aten.layer_norm.default":
            return self.layer_norm_split(args, kwargs)
        if split == "aten.gelu.default":
            if kwargs.get("approximate", args[1] if len(args) > 1 else "none") != "tanh":
                raise DomainError("device GELU is the tanh form only")
            x = args[0]
            return self.dev.pack(self.dev.gelu_tanh(self.dev.operand(x)), x.dtype)
        if split == "aten.where.ScalarOther":
            return self.layout("aten.where.ScalarOther", args, kwargs)
        if route.get("adapter") in ("aten.index.Tensor", "aten.to.device"):
            return self.layout(route["adapter"], args, kwargs)
        if split is not None:
            raise DomainError(f"no executor adapter for split {split}")
        if t in (QLINEAR, QCONV, QK, PV, QACT):
            return self.atlas(t, args, kwargs, routes, execution)
        if execution == "device" and t != "aten.to.dtype" and t not in LAYOUT_TARGETS:
            return self.placed(t, args, kwargs, routes, route)
        if t in BINARY:
            alpha = kwargs.get("alpha", 1)
            return H.binary(BINARY[t], args[0], args[1], alpha=alpha)
        return self.layout(t, args, kwargs)

    def _fused(self):
        """softmax_f32 / layer_norm_bf16 provider: the fused CUDA kernels (host_math_cuda) on the CUDA backend, the
        torch versions (host_math_cc, one launch per step) on the Triton backend. Bit-identical
        (tests/test_host_math_cuda.py)."""
        if self.dev.backend == "cuda" and self.device.type == "cuda":
            from . import host_math_cuda
            return host_math_cuda
        return HM

    def cc1128(self, t, args, kwargs, routes, execution, route):
        """atlascc-20261128 routes that differ from 3e52f0fd's: host binary32 composites (reference_eval host.py,
        ported in host_math_cc) and promoted source arithmetic composed as numerical stages (reference_eval
        stages._call_promoted_mul: exact BF16->F32 cast, host F32 op, RNE narrowing for a scalar or in-place
        destination), which is the host binary op on the promoted operands. Anything else: NotImplemented."""
        if route.get("stages") or (route.get("stages") is None and execution == "device"
                                   and routes == ["source_exact_float_device", "source_float_arithmetic"]):
            if t in ("aten.add.Tensor", "aten.mul.Tensor", "aten.sub.Tensor", "aten.add_.Tensor", "aten.mul_.Tensor"):
                if kwargs.get("alpha", 1) != 1:
                    raise DomainError("staged source arithmetic with alpha is unqualified")
                return H.binary(t.split(".")[1].rstrip("_"), args[0], args[1])
            if t == "aten.to.dtype" and node_is_functionalized_add_(route):
                # functionalize split a promoted in-place add_ into id~add (here: host F32 add of the exactly widened
                # operands) and id = to.dtype(id~add, bf16), the declared exact-float narrowing (source RNE)
                return NotImplemented
            raise DomainError(f"no cc1128 adapter for staged {t}")
        if execution != "host":
            return NotImplemented
        x = args[0] if args else None
        if t in SOFTMAX:
            if t == "aten._softmax.default" and len(args) > 2 and args[2] is not False:
                raise DomainError("half_to_float softmax is not qualified")
            dt = x.dtype
            if t == "aten.softmax.int":
                req = args[2] if len(args) > 2 else kwargs.get("dtype")
                if req is not None:
                    dt = tdtype(req)
            return H.pack(self._fused().softmax_f32(x, args[1]), dt)
        if t == "aten.silu.default":
            self.dev.require(torch.isfinite(x.float()), "source SiLU is qualified for finite inputs")
            return H.pack(HM.silu_f32(x), x.dtype)
        if t == "aten.gelu.default":
            approx = args[1] if len(args) > 1 else kwargs.get("approximate", "none")
            return H.pack(HM.gelu_f32(x, approx), x.dtype)
        if t in ("aten.layer_norm.default", "aten.native_layer_norm.default"):
            if x.dtype != torch.bfloat16 or t != "aten.layer_norm.default":
                raise DomainError("host layer_norm port covers the BF16 source form only")
            shape = list(args[1])
            w = args[2] if len(args) > 2 else kwargs.get("weight")
            b = args[3] if len(args) > 3 else kwargs.get("bias")
            eps = args[4] if len(args) > 4 else kwargs.get("eps", 1e-5)
            if list(x.shape[x.dim() - len(shape):]) != shape:
                raise DomainError("normalization shape must match trailing source dimensions")
            return H.pack(self._fused().layer_norm_bf16(x, len(shape), w, b, eps), torch.bfloat16)
        if t == "aten.mean.dim":
            keep = args[2] if len(args) > 2 else kwargs.get("keepdim", False)
            if x.dtype != torch.float32 or kwargs.get("dtype") is not None:
                raise DomainError("the torch f32 sum order is qualified for an f32 operand")
            self.dev.require(torch.isfinite(x), "the torch f32 sum order is qualified for finite inputs")
            return HM.mean_torch_order(x, args[1], keep)
        if t == "aten.rsqrt.default" and x.dtype == torch.float32:
            self.dev.require(torch.isfinite(x) & (x >= 0), "source f32 rsqrt is qualified for finite nonnegative inputs")
            return HM.rsqrt_f32(x)
        return NotImplemented

    def atlas(self, t, args, kwargs, routes, execution):
        d = self.dev
        if t == QACT:
            x, mode, reduce, rule, static_exp, code_dtype, tag, rows = _args(
                args, kwargs, ("x", "mode", "reduce", "rule", "static_exp", "code_dtype", "tag", "rows"),
                {"tag": "", "rows": 32})
            if code_dtype != "uint8":
                raise DomainError("activation quantizer requires uint8 codes")
            if execution == "host" and routes != ["source_" + mode + "_quantize"]:
                raise DomainError("host activation quantizer requires its authenticated selected route")
            d.count("quantize_" + ("host" if execution == "host" else "device"))
            return d.quantize_act(x, mode, reduce, rule, static_exp, rows)
        if routes != ["source_already_quantized"]:
            raise DomainError(f"contraction route {routes}")
        if t in (QLINEAR, QCONV):
            names = ("x_codes", "x_exp", "w_codes", "w_exp", "bias", "out_dtype", "weight_format")
            if t == QCONV:
                names += ("batch", "out_h", "out_w")
            vals = _args(args, kwargs, names)
            xc, xe, wc, we, bias, out_dtype, wf = vals[:7]
            if wf != "atlas_e4m3" or out_dtype not in ("bfloat16", "float32"):
                raise DomainError("qlinear requires atlas_e4m3 and bfloat16/float32 output")
            if bias is not None:
                raise DomainError("in-op bias: needs the stage contract (not in these graphs)")
            lead = xc.shape[:-1]
            a = xc.reshape(-1, xc.shape[-1])
            ax = torch.broadcast_to(xe.to(torch.int64), xc.shape[:-1] + (1,)).reshape(-1, 1)
            words = d.contraction(a, ax, wc, we, b_constant=True).reshape(*lead, wc.shape[0])
            out = from_bits16(words)
            if t == QCONV:
                B, oh, ow = vals[7:]
                out = out.reshape(B, oh, ow, -1).permute(0, 3, 1, 2).contiguous()
            return out if out_dtype == "bfloat16" else out.float()
        if t == QK:
            q, qe, k, ke = _args(args, kwargs, ("q_codes", "q_exp", "k_codes", "k_exp"))
            return from_bits16(d.contraction(q, qe, k, ke)).float()
        p, pe, vt, ve, shift = _args(args, kwargs, ("p_codes", "p_exp", "vt_codes", "v_exp", "pop_shift"), {"pop_shift": 0})
        if shift != 0:
            raise DomainError("PV pop_shift needs a declared qualified folded arithmetic rule")
        return from_bits16(d.contraction(p, pe, vt, ve)).float()

    def placed(self, t, args, kwargs, routes, route):
        """placed_device.call."""
        d = self.dev
        composite_silu = t == "aten.silu.default" and routes == ["source_exact_float_device", "source_pointwise_math"]
        if "source_exact_float_device" in routes and not composite_silu:
            if routes != ["source_exact_float_device"]:
                raise DomainError("conflicting exact-float numerical routes")
            return self.exact_float(t, args, kwargs)
        if t in SOFTMAX or "source_masked_softmax" in routes or "source_softmax" in routes:
            if routes not in (["source_masked_softmax"], ["source_softmax"]) or t not in SOFTMAX:
                raise DomainError(f"softmax route {routes} for {t}")
            if args[1] not in (-1, args[0].dim() - 1) or len(args) > 2 and args[2] not in (None, False) or kwargs:
                raise DomainError("selected softmax requires the final axis and no dtype modifier")
            return d.masked_softmax(args[0], route.get("softmax") or {}, masked=routes == ["source_masked_softmax"])
        if t in BINARY and BINARY[t] in ("add", "sub", "mul", "div"):
            if kwargs.get("alpha", 1) != 1 or kwargs.get("rounding_mode") is not None:
                raise DomainError("placed-device scalar modifier is unqualified")
            dtype = torch.float32 if any(isinstance(a, torch.Tensor) and a.dtype == torch.float32 for a in args) \
                else torch.bfloat16
            return d.pack(d.pointwise(BINARY[t], [d.operand(a) for a in args]), dtype)
        x = args[0]
        if t == "aten.rsqrt.default":
            return d.pack(d.pointwise("rsqrt", [d.operand(x)]), x.dtype)
        if t == "aten.silu.default":
            return d.pack(d.silu(d.operand(x)), x.dtype)
        if t == "aten.pow.Tensor_Scalar":
            if args[1] != 2:
                raise DomainError("placed-device power requires source square exponent 2")
            w = d.operand(x)
            return d.pack(d.pointwise("mul", [w, w]), x.dtype)
        raise DomainError(f"no placed-device adapter for {t} {routes}")

    def exact_float(self, t, args, kwargs):
        """placed_device._exact_float: IEEE BF16 add/sub RNE, F32 add/sub at the source dtype, sign flips."""
        if t in ("aten.add.Tensor", "aten.sub.Tensor"):
            if kwargs.get("alpha", 1) != 1:
                raise DomainError("exact-float scalar modifier is unqualified")
            dtype = H.result_dtype(*args)
            if dtype == torch.bfloat16 and all(isinstance(a, torch.Tensor) for a in args):
                return H.bf16_add(*torch.broadcast_tensors(*args), subtract=t == "aten.sub.Tensor")
            ops = [H.operand(a, dtype, self.device) for a in args]
            for o in ops:
                self.dev.require(torch.isfinite(o), "exact-float nonfinite F32 arithmetic is unqualified")
            return H.pack((torch.add if t == "aten.add.Tensor" else torch.sub)(*ops), dtype)
        if t == "aten.neg.default":
            x = args[0]
            if x.dtype == torch.bfloat16:
                return from_bits16(bits16(x) ^ 0x8000)
            return (bits32(x) ^ 0x80000000).to(torch.int32).view(torch.float32)
        raise DomainError("unsupported source_exact_float_device route operation: " + t)

    def mean_split(self, args, kwargs):
        """mean(dim=-1): device reduction sum (tiled, RNE operand narrowing, -0 -> +0), widened exactly, then the
        host f32_div by N (an IEEE divide by a device tensor)."""
        x, dims = args[0], args[1]
        keep = args[2] if len(args) > 2 else kwargs.get("keepdim", False)
        if [dd % x.dim() for dd in dims] != [x.dim() - 1]:
            raise DomainError("split mean supports the last axis only")
        d = self.dev
        total = d.tiled_row_sum(d.reduction_operand(d.operand(x)))
        if keep:
            total = total.unsqueeze(-1)
        return H.binary("div", from_bits16(total).float(), x.shape[-1])

    def layer_norm_split(self, args, kwargs):
        """model2MLIR build_layer_norm_body under the plan's routes (see refeval/run_ref._layer_norm_split)."""
        x, shape, w, b = args[:4]
        eps = args[4] if len(args) > 4 else kwargs.get("eps", 1e-5)
        if list(shape) != [x.shape[-1]] or w is None or b is None:
            raise DomainError("split layer_norm supports one trailing axis with weight and bias")
        xw, ww, bw = (convert(v, torch.float32) for v in (x, w, b))
        mean = self.mean_split([xw, [-1], True], {})
        cen = H.binary("sub", xw, mean)
        var = self.mean_split([H.binary("mul", cen, cen), [-1], True], {})
        ve = H.binary("add", var, float(eps))
        rstd = self.dev.pack(self.dev.pointwise("rsqrt", [self.dev.operand(ve)]), torch.float32)
        out = H.binary("add", H.binary("mul", H.binary("mul", cen, rstd), ww), bw)
        return convert(out, x.dtype)

    # ------------------------------------------------------------------ layout and casts (no arithmetic)
    def layout(self, t, args, kwargs):
        if t == "aten.to.dtype" or t == "aten.to.dtype_layout":
            dt = tdtype(args[1] if t == "aten.to.dtype" else kwargs.get("dtype", args[0].dtype))
            return convert(args[0], dt)
        if t == "aten._assert_tensor_metadata.default":
            x = args[0]
            if kwargs.get("dtype") is not None and tdtype(kwargs["dtype"]) != x.dtype:
                raise DomainError("source dtype assertion failed")
            if kwargs.get("size") is not None and tuple(kwargs["size"]) != tuple(x.shape):
                raise DomainError("source shape assertion failed")
            return None
        if t == "<built-in function getitem>":
            return args[0][args[1]]
        if t == "aten.cat.default":
            return torch.cat(list(args[0]), dim=args[1] if len(args) > 1 else 0)
        x = args[0]
        if t == "aten.unsqueeze.default":
            return x.unsqueeze(args[1])
        if t == "aten.transpose.int":
            return x.transpose(args[1], args[2])
        if t == "aten.permute.default":
            return x.permute(*args[1])
        if t in ("aten.reshape.default", "aten.view.default"):
            return x.reshape(*args[1])
        if t == "aten.expand.default":
            return x.expand(*args[1])
        if t == "aten.expand_as.default":
            return x.expand_as(args[1])
        if t in ("aten.contiguous.default", "aten.clone.default"):
            if isinstance(x, torch.Tensor) and x.dim() == 0:
                return x.clone()
            return x.contiguous().clone()
        if t in ("aten.detach.default", "aten.alias.default", "aten.lift_fresh_copy.default", "aten.detach_.default"):
            return x
        if t == "aten.slice.Tensor":
            dim = args[1] if len(args) > 1 else 0
            start = args[2] if len(args) > 2 else None
            end = args[3] if len(args) > 3 else None
            step = args[4] if len(args) > 4 else 1
            idx = [slice(None)] * x.dim()
            idx[dim % x.dim()] = slice(start, end, step)
            return x[tuple(idx)]
        if t == "aten.select.int":
            return x.select(args[1], args[2])
        if t == "aten.split.Tensor":
            return tuple(torch.split(x, args[1], dim=args[2] if len(args) > 2 else 0))
        if t == "aten.flatten.using_ints":
            return x.flatten(args[1] if len(args) > 1 else 0, args[2] if len(args) > 2 else -1)
        if t in ("aten.ones.default", "aten.zeros.default", "aten.full.default", "aten.new_ones.default"):
            shape = args[1] if t == "aten.new_ones.default" else args[0]
            dt = tdtype(kwargs["dtype"]) if kwargs.get("dtype") else (x.dtype if t == "aten.new_ones.default"
                                                                      else torch.float32)
            fill = args[1] if t == "aten.full.default" else (0 if t == "aten.zeros.default" else 1)
            return H.pack(torch.full(tuple(shape), float(fill), dtype=torch.float32, device=self.device), dt) \
                if dt in (torch.float32, torch.bfloat16) else torch.full(tuple(shape), fill, dtype=dt, device=self.device)
        if t == "aten.arange.default":
            dt = tdtype(kwargs["dtype"]) if kwargs.get("dtype") else torch.int64
            if dt != torch.int64:
                raise DomainError("arange: int64 only")
            return torch.arange(args[0], dtype=torch.int64, device=self.device)
        if t == "aten.to.device":
            dt = tdtype(args[2]) if len(args) > 2 and args[2] is not None else x.dtype
            if x.dtype == torch.float32 and dt == torch.bool:
                return x != 0
            return convert(x, dt)
        if t == "aten.index.Tensor":
            key = tuple(slice(None) if i is None else i for i in args[1])
            return x[key].contiguous()
        if t == "aten.where.ScalarOther":
            dt = H.result_dtype(args[1])
            out = torch.where(args[0], H.operand(args[1], dt, self.device), H.operand(args[2], dt, self.device))
            return H.pack(out, dt)
        if t == "aten.__and__.Tensor":
            return torch.bitwise_and(args[0], args[1])
        if t == "aten.dropout.default":
            if args[2] is not False:
                raise DomainError("training dropout is unqualified")
            return x
        raise DomainError(f"no executor handler for {t}")

    # ------------------------------------------------------------------ softmax domain observation
    def record_spans(self, on=True):
        """Collect, per softmax node, the max kept-score span, the empty-row count and the rows over 80 (device
        scalars; a CUDA-graph capture keeps the list and replays recompute it). Observation only."""
        self.dev.span_records = [] if on else None

    @staticmethod
    def span_summary(records):
        """{max_span, max_span_node, empty_rows, rows_over_80, nodes_over_80, softmax_nodes} of span records."""
        if not records:
            return {"softmax_nodes": 0, "max_span": None, "max_span_node": None, "max_rowmax": None,
                    "max_rowmax_node": None, "min_rowmax": None, "rows_rowmax_over_48": 0, "empty_rows": 0,
                    "rows_over_80": 0, "nodes_over_80": []}
        vals = torch.stack([torch.stack([r[k].double() for k in range(1, 7)]) for r in records]).cpu()
        i = int(torch.argmax(vals[:, 0]))
        j = int(torch.argmax(vals[:, 3]))
        return {"softmax_nodes": len(records), "max_span": float(vals[i, 0]), "max_span_node": records[i][0],
                "max_rowmax": float(vals[j, 3]), "max_rowmax_node": records[j][0], "min_rowmax": float(vals[:, 4].min()),
                "rows_rowmax_over_48": int(vals[:, 5].sum()),
                "empty_rows": int(vals[:, 1].sum()), "rows_over_80": int(vals[:, 2].sum()),
                "nodes_over_80": [r[0] for r, v in zip(records, vals) if v[2] > 0],
                "nodes_with_empty_rows": [r[0] for r, v in zip(records, vals) if v[1] > 0]}

    # ------------------------------------------------------------------ run
    def last_uses(self):
        if getattr(self, "_last", None) is None:
            from .functionalize import _refs
            owner = {r["id"]: n["id"] for n in self.nodes for r in n.get("results", []) if "id" in r}
            last = {}
            for i, n in enumerate(self.nodes):
                for r in _refs([n.get("args"), n.get("kwargs")], []):
                    last[owner.get(r, r)] = i
            self._last = {}
            for nid, i in last.items():
                self._last.setdefault(i, []).append(nid)
        return self._last

    def run(self, inputs=None, supplied: Path | None = None, observer=None, stop_after=None, defer=False,
            keep_env=True, flush=True):
        """Execute every node. observer(node, value) sees each result. Returns (outputs, env).
        defer: queue domain checks and resolve them once at the end (the earliest failing node is still the one
        reported). keep_env=False frees each value after its last use."""
        self.dev.defer = defer
        H.require = self.dev.require
        if not flush:                          # CUDA-graph capture: the caller resolves self.dev.pending later
            try:
                return self._run(inputs, supplied, observer, stop_after, keep_env)
            finally:
                self.dev.defer = False
        try:
            return self._run(inputs, supplied, observer, stop_after, keep_env)
        finally:
            failed = self.dev.flush()
            self.dev.defer = False
            if failed is not None:
                nid = failed[0]
                node = next((n for n in self.nodes if n["id"] == nid), {"target": "?"})
                raise NodeError(nid, node.get("target"), DomainError(failed[1]))

    def _run(self, inputs, supplied, observer, stop_after, keep_env):
        if inputs is None:
            inputs = load_inputs(self.capture, self.nodes, self.device, supplied)
        self.dev.relaxed = {}
        env = {}
        done = []
        self._results = getattr(self, "_results", None) or {
            n["id"]: [r["id"] for r in n.get("results", []) if "id" in r] for n in self.nodes}
        out = None
        for node in self.nodes:
            try:
                if node["op"] == "placeholder":
                    value = self.placeholder(node, inputs)
                else:
                    args = _resolve(node.get("args", []), env)
                    kwargs = _resolve(node.get("kwargs", {}), env)
                    if node.get("target") == "<built-in function getitem>" and isinstance(node["args"][0], dict) \
                            and isinstance(env.get(node["args"][0].get("node_id")), (tuple, list)):
                        args[0] = env[node["args"][0]["node_id"]]       # as reference_eval: index the container
                    if node["op"] == "output":
                        out = args[0]
                        if observer is not None:
                            observer(node, out)
                        break
                    value = self.call(node, args, kwargs)
            except (DomainError, ValueError, KeyError, IndexError, RuntimeError) as e:
                raise NodeError(node["id"], node.get("target"), e) from e
            env[node["id"]] = value
            for i, r in enumerate(node.get("results", [])):
                if "id" in r:
                    env[r["id"]] = value[i] if len(node["results"]) > 1 else value
            if observer is not None:
                observer(node, value)
            if stop_after is not None and node["id"] == stop_after:
                break
            if not keep_env:
                for nid in self.last_uses().get(len(done), ()):
                    for k in [nid, *self._results.get(nid, ())]:
                        env.pop(k, None)
            done.append(node["id"])
        return out, env


def node_is_functionalized_add_(route):
    return route.get("target") == "aten.add_.Tensor" and [x[0] for x in route.get("stage_routes") or []] == [
        "source_exact_float_device", "source_float_arithmetic", "source_exact_float_device"]


LAYOUT_TARGETS = {"aten.unsqueeze.default", "aten.transpose.int", "aten.permute.default", "aten.reshape.default",
                  "aten.view.default", "aten.expand.default", "aten.expand_as.default", "aten.contiguous.default",
                  "aten.clone.default", "aten.detach.default", "aten.alias.default", "aten.slice.Tensor",
                  "aten.select.int", "aten.split.Tensor", "aten.flatten.using_ints", "aten.cat.default",
                  "<built-in function getitem>", "aten._assert_tensor_metadata.default", "aten.dropout.default"}


def convert(x: torch.Tensor, dt: torch.dtype):
    """evaluator._convert: identity, exact widening, RNE narrowing of finite F32 only."""
    if x.dtype == dt:
        return x.clone()
    if x.dtype == torch.bfloat16 and dt == torch.float32:
        return x.float()
    if x.dtype == torch.float32 and dt == torch.bfloat16:
        return H.to_bf16_checked(x)
    if x.dtype in (torch.int64, torch.int32, torch.uint8, torch.bool) and dt == torch.float32:
        return x.to(torch.float32)
    raise DomainError(f"unsupported source dtype conversion {x.dtype} to {dt}")
