"""Rewrite the capture's in-place FX nodes into functional ones that reference_eval can evaluate.

reference_eval (atlascc 3e52f0fd) has no handler for ``aten.empty_like``, ``aten.copy_`` or ``aten.add_``
(``inspect_ops`` reports them unsupported), and its tensors are immutable. The SmolVLA graphs use them in two
fixed patterns only, which are rewritten here without changing any arithmetic:

1. RoPE output buffer::

       E = empty_like(X); S0 = slice(E, d, 0, h); copy_(S0, A); S1 = slice(E, d, h, end); copy_(S1, B); ... E ...

   becomes ``E~cat = cat([A, B], d)`` placed at the last ``copy_``; later reads of E read ``E~cat``. The pass
   checks that the slices tile E's axis d exactly, that the copies do not change dtype or shape, and that
   nothing else reads E, the slices or the copies.

2. Residual ``add_(self, other)``: becomes ``aten.add.Tensor``. When ``self``'s dtype differs from the promoted
   dtype (layer 0's bf16 + f32), it becomes ``id~add = add(self, other)`` in the promoted dtype then
   ``id = to.dtype(id~add, self.dtype)``, which is what torch's in-place add does and what atlascc's capture
   lowers it to (bf16_to_f32 -> f32_add -> f32_to_bf16). Nothing may read ``self`` after the ``add_``.

Synthetic nodes keep the original node's provenance in ``synthetic_of``; their placement is decided by the caller.
Pure Python, so the atlasc install's Python and the executor's share it.
"""
from __future__ import annotations

import copy
from typing import Any

BIG = 9223372036854775807


def _refs(value, out):
    if isinstance(value, dict):
        if "node_id" in value or "value_id" in value:
            out.append(value.get("node_id", value.get("value_id")))
        else:
            for v in value.values():
                _refs(v, out)
    elif isinstance(value, list):
        for v in value:
            _refs(v, out)
    return out


def _replace(value, old, new):
    if isinstance(value, dict):
        if value.get("node_id") == old or value.get("value_id") == old:
            return {"node_id": new}
        return {k: _replace(v, old, new) for k, v in value.items()}
    if isinstance(value, list):
        return [_replace(v, old, new) for v in value]
    return value


def _value_ids(node):
    """Ids a later node may use to reference this node's results."""
    return {node["id"], *(r["id"] for r in node.get("results", []) if "id" in r)}


def functionalize(nodes: list[dict]) -> tuple[list[dict], dict[str, Any]]:
    """Return (new node list, record). Raises ValueError on any pattern it does not prove."""
    nodes = copy.deepcopy(nodes)
    by_id = {n["id"]: n for n in nodes}
    owner = {}
    for n in nodes:
        for v in _value_ids(n):
            owner[v] = n["id"]
    users: dict[str, list[str]] = {}
    for n in nodes:
        for r in _refs([n.get("args"), n.get("kwargs")], []):
            users.setdefault(owner.get(r, r), []).append(n["id"])
    order = {n["id"]: i for i, n in enumerate(nodes)}
    drop: set[str] = set()
    insert_after: dict[str, list[dict]] = {}
    rename: dict[str, str] = {}          # empty_like id -> cat id, applied to readers after the copies
    record = {"rope_buffers": 0, "add_inplace": 0, "add_inplace_cast": 0, "synthetic_of": {}}

    def shape(nid):
        return by_id[nid]["results"][0]["shape"], by_id[nid]["results"][0]["dtype"]

    for n in nodes:
        if n.get("target") != "aten.empty_like.default":
            continue
        e = n["id"]
        slices, copies, readers = [], [], []
        for u in users.get(e, []):
            un = by_id[u]
            if un.get("target") == "aten.slice.Tensor" and _refs(un["args"][:1], []) == [e]:
                slices.append(u)
            else:
                readers.append(u)
        for s in slices:
            us = users.get(s, [])
            if len(us) != 1 or by_id[us[0]].get("target") != "aten.copy_.default" or _refs(by_id[us[0]]["args"][:1], []) != [s]:
                raise ValueError(f"empty_like {e}: slice {s} is not written by exactly one copy_")
            c = us[0]
            if users.get(c):
                raise ValueError(f"empty_like {e}: copy_ result {c} is read")
            copies.append(c)
        last_copy = max(copies, key=order.get) if copies else None
        if not copies or any(order[r] < order[last_copy] for r in readers):
            raise ValueError(f"empty_like {e}: read before it is fully written")
        axis = {by_id[s]["args"][1] for s in slices}
        if len(axis) != 1:
            raise ValueError(f"empty_like {e}: slices on several axes")
        axis = axis.pop()
        eshape, edtype = shape(e)
        rank = len(eshape)
        ax = axis % rank
        spans = sorted(((by_id[s]["args"][2], min(by_id[s]["args"][3], eshape[ax]), s) for s in slices))
        cursor = 0
        parts = []
        for start, stop, s in spans:
            if start != cursor or (len(by_id[s]["args"]) > 4 and by_id[s]["args"][4] != 1):
                raise ValueError(f"empty_like {e}: slices do not tile axis {axis}")
            c = users[s][0]
            src = _refs(by_id[c]["args"][1:2], [])[0]
            sshape, sdtype = shape(owner.get(src, src))
            if sdtype != edtype or sshape != shape(s)[0]:
                raise ValueError(f"empty_like {e}: copy_ {c} changes dtype or shape")
            parts.append({"node_id": owner.get(src, src)})
            cursor = stop
        if cursor != eshape[ax]:
            raise ValueError(f"empty_like {e}: slices do not cover axis {axis}")
        cat_id = e + "~cat"
        cat = {"id": cat_id, "op": "call_function", "target": "aten.cat.default", "args": [parts, axis], "kwargs": {},
               "results": [{"id": cat_id + ":r0", "dtype": edtype, "shape": eshape}]}
        insert_after.setdefault(last_copy, []).append(cat)
        drop.update([e, *slices, *copies])
        rename[e] = cat_id
        record["rope_buffers"] += 1
        record["synthetic_of"][cat_id] = e

    for n in nodes:
        if n.get("target") != "aten.add_.Tensor":
            continue
        a = _refs(n["args"], [])
        self_id = owner.get(a[0], a[0])
        if any(order[u] > order[n["id"]] for u in users.get(self_id, [])):
            raise ValueError(f"add_ {n['id']}: self is read after the in-place add")
        if set(n.get("kwargs", {})) - {"alpha"} or n.get("kwargs", {}).get("alpha", 1) != 1 or len(n["args"]) != 2:
            raise ValueError(f"add_ {n['id']}: unsupported signature")
        sdtype = shape(self_id)[1]
        other = n["args"][1]
        odtype = shape(owner.get(_refs([other], [])[0]))[1] if _refs([other], []) else sdtype
        n["target"] = "aten.add.Tensor"
        record["add_inplace"] += 1
        if odtype != sdtype:
            if {sdtype, odtype} != {"bfloat16", "float32"}:
                raise ValueError(f"add_ {n['id']}: unsupported dtype pair")
            add_id = n["id"] + "~add"
            add = {"id": add_id, "op": "call_function", "target": "aten.add.Tensor", "args": n["args"], "kwargs": {},
                   "results": [{"id": add_id + ":r0", "dtype": "float32", "shape": n["results"][0]["shape"]}]}
            n["args"] = [{"node_id": add_id}, {"kind": "dtype", "value": f"torch.{sdtype}"}]
            n["target"] = "aten.to.dtype"
            insert_after.setdefault("<before>" + n["id"], []).append(add)
            record["add_inplace_cast"] += 1
            record["synthetic_of"][add_id] = n["id"]

    out = []
    for n in nodes:
        for extra in insert_after.get("<before>" + n["id"], []):
            out.append(extra)
        if n["id"] in drop:
            for extra in insert_after.get(n["id"], []):
                out.append(extra)
            continue
        for old, new in rename.items():
            n["args"] = _replace(n.get("args", []), old, new)
            n["kwargs"] = _replace(n.get("kwargs", {}), old, new)
        out.append(n)
        for extra in insert_after.get(n["id"], []):
            out.append(extra)
    record["dropped"] = len(drop)
    return out, record
