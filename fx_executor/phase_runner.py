"""One phase graph as a callable for a server: wire tensors in (graph input order), result tensors out, plus the
softmax domain observation of that call. Eager, or replayed from a CUDA graph captured on the first call.

A refusal (a domain guard of the selected route, or of the diagnostic relaxation in effect) raises NodeError: no
outputs are returned for that call, in either mode. Values are never computed through a failed guard.

usage: r = PhaseRunner(Executor(capture, routes, ...), cuda_graph=True); outputs, spans = r(list_of_tensors)
"""
from __future__ import annotations

import torch

from .executor import Executor, NodeError
from .bits import DomainError

WIRE = {"bfloat16": "BF16", "float32": "F32", "int64": "I64", "bool": "BOOL", "int32": "I32", "uint8": "U8"}


class PhaseRunner:
    def __init__(self, ex: Executor, cuda_graph: bool = False):
        self.ex = ex
        self.cuda_graph = bool(cuda_graph)
        self.users = [n for n in ex.nodes if n["op"] == "placeholder" and n.get("input_kind") == "USER_INPUT"]
        self.graph = None

    def input_specs(self):
        """[(placeholder id, wire dtype, shape)] in graph input order."""
        return [(n["id"], WIRE[n["results"][0]["dtype"].removeprefix("torch.")], list(n["results"][0]["shape"]))
                for n in self.users]

    def _inputs(self, tensors):
        if len(tensors) != len(self.users):
            raise ValueError(f"{len(tensors)} inputs, the graph takes {len(self.users)}")
        return {n["id"]: t.to(self.ex.device) for n, t in zip(self.users, tensors)}

    def __call__(self, tensors):
        """-> (list of result tensors on the executor device, span summary dict)."""
        inputs = self._inputs(tensors)
        if not self.cuda_graph:
            self.ex.record_spans(True)
            try:
                with torch.no_grad():
                    out, _ = self.ex.run(inputs=inputs, defer=True, keep_env=False)
                spans = Executor.span_summary(self.ex.dev.span_records)
            finally:
                self.ex.record_spans(False)
            return list(out), spans
        if self.graph is None:
            self._capture(inputs)
        for k, v in inputs.items():
            self.static[k].copy_(v)
        self.graph.replay()
        if self.checks:
            ok = torch.stack([c[2] for c in self.checks]).cpu()
            bad = (~ok).nonzero()
            if len(bad):
                nid, reason = self.checks[int(bad[0])][:2]
                node = next((n for n in self.ex.nodes if n["id"] == nid), {"target": "?"})
                raise NodeError(nid, node.get("target"), DomainError(reason))
        spans = Executor.span_summary(self.span_records)
        return [o.clone() for o in self.out], spans

    def _capture(self, inputs):
        """run_chunk.GraphPhase's recipe: two warm-up runs on a side stream (checks resolved: a refused first call
        raises here), then capture with deferred checks and the span records as graph outputs."""
        ex = self.ex
        self.static = {k: v.clone() for k, v in inputs.items()}
        ex.dev.track_relaxed = False
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), torch.no_grad():
            for _ in range(2):
                ex.run(inputs=self.static, defer=True, keep_env=False)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        ex.record_spans(True)
        try:
            with torch.no_grad(), torch.cuda.graph(graph):
                out, _ = ex.run(inputs=self.static, defer=True, keep_env=False, flush=False)
        finally:
            self.span_records = ex.dev.span_records
            ex.record_spans(False)
        self.checks, ex.dev.pending = ex.dev.pending, []
        self.out = list(out)
        self.graph = graph
