"""REPORT.md of a suite run (fx_executor/tests/suite.py): gate table, speed table, kernel profile, reference timings."""
from __future__ import annotations

import json
from pathlib import Path


def _i(v):
    return "" if v is None else f"{v:,}"


def _s(v, nd=3):
    return "" if v is None else f"{v:.{nd}f}"


def _load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.is_file() else None


def reference_timings(run: Path):
    """Stock reference_eval CPU seconds from the record.json files the run used."""
    from fx_executor.tests import suite as S
    rows = []
    for name, _, ref, _ in S.DENOISE_REFS:
        r = _load(ref / "record.json")
        if r:
            rows.append((f"denoise_step, stock reference_eval (numpy, 1 CPU core): {name}", r.get("seconds"), str(ref)))
    r = _load(S.DEPLOY_REF / "record.json")
    if r:
        rows.append(("denoise_step, stock reference_eval, deployed SelectedDecisions, capture inputs", r.get("seconds"),
                     str(S.DEPLOY_REF)))
    import subprocess
    for f, ref, _, state in S.prefix_refs():
        r = _load(ref / "record.json")
        secs = r.get("seconds") if r else None
        if r is None and state == "RUNNING":
            pids = subprocess.run(["pgrep", "-f", f"python3 -B .*run_ref_cc.py .*{ref}"], capture_output=True,
                                  text=True).stdout.split()
            el = [int(subprocess.run(["ps", "-o", "etimes=", "-p", p], capture_output=True, text=True).stdout or 0)
                  for p in pids]
            state = f"RUNNING, {max(el) / 3600:.2f} h so far at report time" if el else state
        rows.append((f"prefix, stock reference_eval: frame {f}", secs, f"{ref} ({state})"))
    return rows


def write_report(run: Path, gates):
    env = _load(run / "env.json") or {}
    bench = _load(run / "bench/bench.json")
    prof = _load(run / "bench/profile.json")
    L = []
    w = L.append
    w("# Exactness and speed suite: GPU executor on atlascc-20261128 (cc1128)\n")
    w(f"Run `{run}`, started {env.get('started', '?')}. Executor `{env.get('fx_executor', '?')}` at git "
      f"`{env.get('git_rev', '?')[:12]}`{' (tracked files modified)' if env.get('git_dirty_tracked') else ''}; "
      f"torch {env.get('torch', '?')}, triton {env.get('triton', '?')}; atlascc install `{env.get('atlascc_install', '?')}`.")
    w(f"GPU {env.get('suite_gpu', '?')} at start: {'; '.join(env.get('nvidia_smi', []))}; load average "
      f"{', '.join(f'{x:.1f}' for x in env.get('loadavg', []))} on {env.get('cpus', '?')} CPUs.\n")
    if "executor_equals_base" in env:
        w(f"Executor code (fx_executor minus tests/ and README) "
          f"{'is identical to' if env['executor_equals_base'] else 'DIFFERS from'} `{env['executor_base']}`; the suite "
          "tests the checkout it sits in.")
    st = _load(run / "deploy/deploy_state.json")
    if st:
        w(f"Deploy `01-deploy-qaft_p3-denoise_step` at run time: "
          f"{st['deploy_status'] if isinstance(st['deploy_status'], str) else st['deploy_status'].get('status')}"
          " (its reference stage had finished; the gates read only finished files).")
    w("")
    counts = {s: sum(g["status"] == s for g in gates) for s in ("PASS", "FAIL", "PENDING", "RECORDED")}
    w(f"**{counts['PASS']} PASS, {counts['FAIL']} FAIL, {counts['PENDING']} PENDING, {counts['RECORDED']} RECORDED.** "
      "Zero tolerance: words are raw BF16 / F32 / integer result words; a gate passes only with 0 mismatching words "
      "and no problem (refusal, shape or dtype difference, unexplained uncompared entry).\n")
    w("## Exactness gates\n")
    w("| # | gate | words compared | mismatches | status | notes |")
    w("|---:|---|---:|---:|---|---|")
    for i, g in enumerate(gates, 1):
        w(f"| {i} | {g['gate']} | {_i(g['words'])} | {_i(g['mismatches'])} | {g['status']} | "
          f"{g['notes'].replace('|', '/')} |")
    w("")
    if bench:
        t = bench["timings"]
        cfg = bench["config"]
        w("## Speed\n")
        w(f"{bench['gpu']}, torch {bench['torch']}. **Timings are on a contended GPU and CPU**: another user's job "
          "keeps the GPU busy and the 40-CPU host ran at the load average shown (eager mode is CPU-dispatch bound), "
          "so the utilization column (nvidia-smi, 200 ms samples during the block, all processes) is part of "
          f"each number. Median of {cfg['repeats']} timed repeats after {cfg['warmup']} warm-up runs; wall time with "
          "a device synchronize around each repeat.\n")
        w("| phase | eager median s (min) | CUDA graph median s (min) | graph speedup | GPU util % during eager / graph "
          "(median) | load avg (1 min) | notes |")
        w("|---|---:|---:|---:|---|---|---|")
        notes = {"prefix": "frame 030 inputs" + (" (provisional routes)" if cfg.get("prefix_routes_provisional") else ""),
                 "denoise_step": "step capture inputs",
                 "chunk": "prefix + 10 denoise steps, K / V handoff and f32 Euler on the GPU"}
        for ph in ("prefix", "denoise_step", "chunk"):
            e, g = t.get(f"{ph}_eager"), t.get(f"{ph}_graph")
            if not e or not g:
                continue
            w(f"| {ph} | {e['median']:.3f} ({e['min']:.3f}) | {g['median']:.3f} ({g['min']:.3f}) | "
              f"{e['median'] / g['median']:.1f}x | {e['gpu_load']['util_pct_median']} / {g['gpu_load']['util_pct_median']} | "
              f"{e['gpu_load']['loadavg_before'][0]:.1f} | {notes[ph]} |")
        gc = bench.get("graph_capture", {})
        w("")
        w(f"Peak GPU memory (torch allocator): prefix eager {t['prefix_eager']['peak_allocated_bytes'] / 1e9:.2f} GB, "
          f"denoise_step eager {t['denoise_step_eager']['peak_allocated_bytes'] / 1e9:.2f} GB, chunk eager "
          f"{t['chunk_eager']['peak_allocated_bytes'] / 1e9:.2f} GB; with both phases captured as CUDA graphs "
          f"{t['chunk_graph']['peak_allocated_bytes'] / 1e9:.2f} GB allocated / "
          f"{t['chunk_graph']['peak_reserved_bytes'] / 1e9:.2f} GB reserved (the eager executors stay resident in the "
          f"same process, so this is an upper bound). Graph capture of both phases: {gc.get('seconds', 0):.1f} s.")
        c = bench["chunk_graph_equals_eager"]
        w(f"Chunk: CUDA-graph final x == eager final x on {c['words']:,} words, {c['mismatches']} mismatches.\n")
    if prof:
        w("## Kernel profile\n")
        gk = prof.get("graph_kernels", {})
        w("CUDA-graph replay (torch.profiler, CUDA activity): kernel time by kernel family. This is the GPU-bound part "
          "of a replay; the rest of the replay wall time is gaps between kernels.\n")
        w("| phase | kernels | kernel time ms | busy ms | replay first-to-last ms |")
        w("|---|---:|---:|---:|---:|")
        for ph, d in gk.items():
            w(f"| {ph} | {d['launches']:,} | {d['kernel_us'] / 1e3:.1f} | {d['busy_us'] / 1e3:.1f} | "
              f"{d['first_to_last_us'] / 1e3:.1f} |")
        w("")
        fams = sorted({f for d in gk.values() for f in d["families"]})
        w("| kernel family | " + " | ".join(f"{ph} ms (share, launches)" for ph in gk) + " |")
        w("|---|" + "---:|" * len(gk))
        for f in sorted(fams, key=lambda f: -sum(d["families"].get(f, {}).get("kernel_us", 0) for d in gk.values())):
            cells = []
            for d in gk.values():
                v = d["families"].get(f)
                cells.append(f"{v['kernel_us'] / 1e3:.2f} ({v['share'] * 100:.1f}%, {v['launches']:,})" if v else "")
            w(f"| {f} | " + " | ".join(cells) + " |")
        w("")
        ek = prof.get("eager_kernels", {})
        sync = prof.get("node_class_sync", {})
        w("Eager, per node class: GPU kernel time and launches (torch.profiler, each node in a record_function range) "
          "and wall time with a synchronize after every node (node_class_sync; the per-node sync adds overhead, so it "
          "shows where eager time goes, not the eager total).\n")
        for ph in ek:
            bc = dict(ek[ph]["by_class"])
            sc = sync.get(ph, {}).get("classes", {})
            dev = ek[ph]["device"]
            # kernels not tied to a node range (Triton launches through the driver API): device total - attributed
            un = {}
            for f, v in dev["families"].items():
                a = sum(c["families"].get(f, {}).get("kernel_us", 0) for c in bc.values())
                n = sum(c["families"].get(f, {}).get("launches", 0) for c in bc.values())
                if v["kernel_us"] - a > 1 or v["launches"] - n > 0:
                    un[f] = {"kernel_us": v["kernel_us"] - a, "launches": v["launches"] - n}
            if un:
                bc["unattributed"] = {"kernel_us": sum(v["kernel_us"] for v in un.values()),
                                      "launches": sum(v["launches"] for v in un.values()),
                                      "families": dict(sorted(un.items(), key=lambda kv: -kv[1]["kernel_us"]))}
            tot = sum(v["kernel_us"] for v in bc.values())
            w(f"**{ph}** (eager kernel time {tot / 1e3:.1f} ms in {sum(v['launches'] for v in bc.values()):,} launches; "
              f"synced eager wall {sync.get(ph, {}).get('total_seconds', 0):.2f} s)\n")
            w("| node class | nodes | kernel ms | kernel share | launches | synced wall s | wall share | top kernel families |")
            w("|---|---:|---:|---:|---:|---:|---:|---|")
            for cls in sorted(set(bc) | set(sc), key=lambda c: -bc.get(c, {}).get("kernel_us", 0)):
                v = bc.get(cls, {"kernel_us": 0, "launches": 0, "families": {}})
                s = sc.get(cls, {})
                top = "; ".join(f"{f} {x['kernel_us'] / 1e3:.1f} ms" for f, x in list(v["families"].items())[:3])
                label = ("Triton kernels not tied to a node range (IPT -> IPT matmul, _ew -> restore vmuls / VPU, "
                         "pack -> quantize)" if cls == "unattributed" else prof["classes"].get(cls) or
                         (prof["classes"].get("host_f32_composite", "host binary32 composite") + ": " + cls.split(":")[1]
                          if cls.startswith("host_f32_composite:") else cls))
                w(f"| {label} | {_i(s.get('nodes'))} | {v['kernel_us'] / 1e3:.1f} | "
                  f"{(v['kernel_us'] / tot * 100 if tot else 0):.1f}% | {v['launches']:,} | {_s(s.get('seconds'), 2)} | "
                  f"{(f'{s['share'] * 100:.1f}%' if 'share' in s else '')} | {top} |")
            w("")
        if bench and gk:
            t = bench["timings"]
            ipt = {ph: d["families"].get("IPT kernel (ipt_kernel)", {}).get("kernel_us", 0) / 1e6 for ph, d in gk.items()}
            ktot = {ph: d["kernel_us"] / 1e6 for ph, d in gk.items()}
            chunk_ipt = ipt.get("prefix", 0) + 10 * ipt.get("denoise_step", 0)
            chunk_k = ktot.get("prefix", 0) + 10 * ktot.get("denoise_step", 0)
            chunk_g = t["chunk_graph"]["median"]
            w("### Where the time goes\n")
            w("| phase | eager s | graph s | eager - graph (Python dispatch + launch overhead) | graph kernel time: IPT | "
              "graph kernel time: other kernels | graph gaps (wall - kernel time) |")
            w("|---|---:|---:|---:|---:|---:|---:|")
            for ph in ("prefix", "denoise_step"):
                e, g = t[f"{ph}_eager"]["median"], t[f"{ph}_graph"]["median"]
                w(f"| {ph} | {e:.3f} | {g:.3f} | {e - g:.3f} | {ipt.get(ph, 0):.3f} | {ktot.get(ph, 0) - ipt.get(ph, 0):.3f} | "
                  f"{g - ktot.get(ph, 0):.3f} |")
            w("")
            w("### What a CUDA rewrite of the IPT kernel can buy\n")
            w(f"Per chunk under CUDA graphs: IPT kernel time {chunk_ipt * 1e3:.0f} ms (prefix {ipt.get('prefix', 0) * 1e3:.0f} "
              f"ms + 10 x denoise {ipt.get('denoise_step', 0) * 1e3:.1f} ms) of {chunk_k * 1e3:.0f} ms total kernel time; "
              f"measured chunk replay {chunk_g * 1e3:.0f} ms. An IPT kernel that took no time at all would save at most "
              f"{chunk_ipt / chunk_g * 100:.0f}% of the graph chunk ({chunk_g:.2f} s -> {chunk_g - chunk_ipt:.2f} s); a 3x "
              f"faster one saves {chunk_ipt * 2 / 3 / chunk_g * 100:.0f}%. The remaining "
              f"{(chunk_g - chunk_ipt) * 1e3:.0f} ms are the other "
              f"{gk.get('prefix', {}).get('launches', 0) + 10 * gk.get('denoise_step', {}).get('launches', 0):,} kernels "
              "per chunk (host binary32 composites, casts, VPU lane ops, quantize) and the gaps between them. "
              "Profile kernel durations were measured in separate replays on the same contended GPU.\n")
            # the other half: the largest non-IPT node classes by eager kernel time (prefix + 10 steps)
            ek = prof.get("eager_kernels", {})
            per = {}
            for ph, mult in (("prefix", 1), ("denoise_step", 10)):
                for c, v in ek.get(ph, {}).get("by_class", {}).items():
                    per.setdefault(c, [0.0, 0])
                    per[c][0] += mult * v["kernel_us"] / 1e6
                    per[c][1] += mult * v["launches"]
            top = sorted(per.items(), key=lambda kv: -kv[1][0])[:3]
            if top:
                w("The other half, by node class (eager kernel time per chunk, launches): " + "; ".join(
                    f"{c.replace('host_f32_composite:', 'host composite ')} {s * 1e3:.0f} ms in {n:,} launches"
                    for c, (s, n) in top) + ". These composites are Python loops of one-element-wide torch ops "
                  "(layer_norm's Welford update, softmax's left-to-right max / sum), so fusing each into one kernel "
                  "that keeps the same operation order is the other lever, and it also removes most of the eager "
                  "dispatch overhead. For scale: the 3e52f0fd program's graph chunk was 1.38 s (README, another day).\n")
    rt = reference_timings(run)
    if rt:
        w("## Reference timings (context)\n")
        w("| what | seconds | source |")
        w("|---|---:|---|")
        for a, s, src in rt:
            w(f"| {a} | {_s(s, 0) if s is not None else 'not finished'} | `{src}` |")
        if bench:
            w(f"| denoise_step, GPU executor eager / CUDA graph (this run) | "
              f"{bench['timings']['denoise_step_eager']['median']:.3f} / {bench['timings']['denoise_step_graph']['median']:.3f} | bench |")
            w(f"| prefix, GPU executor eager / CUDA graph (this run) | "
              f"{bench['timings']['prefix_eager']['median']:.3f} / {bench['timings']['prefix_graph']['median']:.3f} | bench |")
        w("")
    from fx_executor.tests import suite as S
    repo = env.get("repo") or str(Path(__file__).resolve().parents[2])
    cc = env.get("atlascc_install") or "/path/to/atlascc-20261128"
    w("## How to rerun\n")
    w("```")
    w(f"cd {repo}")
    w(f"export SUITE_PY={env.get('python') or 'python3'} SUITE_DEMO={S.DEMO} ATLASCC={cc} NPU_MODEL_GIT={S.NPU_MODEL_GIT}")
    w("fx_executor/tests/run_suite.sh                  # new folder ${SUITE_OUT:-./exactness-suite}/run-<time>")
    w("fx_executor/tests/run_suite.sh --only prefix_ref,phase_prefix   # e.g. once the prefix references finish")
    w("SUITE_EXHAUSTIVE=0 fx_executor/tests/run_suite.sh               # recorded 2^32 results instead of rerunning")
    w("python -m fx_executor.tests.suite report RUN_DIR                # rebuild REPORT.md of a run")
    w("```")
    w("The suite tests the checkout it sits in. To test another executor branch (e.g. a CUDA port), merge "
      "`tests/exactness-suite` into it and run the same command there. Needs the git-ignored "
      "`dependencies/fpex/model/bf16_exp_model.py` (run_suite.sh says where to copy it from). The profile finds the "
      "IPT kernel by its name `ipt_kernel`: a renamed kernel would show as 0 ms (extend `bench.kernel_family`).")
    w("Environment knobs: SUITE_GPU (0), SUITE_LOCK (the shared timing lock), SUITE_REPEATS (7), SUITE_OMP_THREADS (8, "
      "C side of the 2^32 checks), SUITE_PY (the vla venv's python). Every GPU command takes the timing lock. CPU "
      f"references the suite makes itself go to {S.REFS} (made once, reused).\n")
    (run / "REPORT.md").write_text("\n".join(L) + "\n")
