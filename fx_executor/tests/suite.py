"""Exactness + speed suite of the GPU executor on atlascc-20261128's program (cc1128), one command:

    fx_executor/tests/run_suite.sh [RUN_DIR] [--only STEP,...] [--skip STEP,...]

Every step writes JSON and a log into RUN_DIR (a new folder; an existing one is refused), then REPORT.md and
gates.json summarise them. Zero tolerance everywhere: a gate passes only with 0 mismatching words and no problem.
Statuses: PASS, FAIL, PENDING (a CPU reference still running), RECORDED (an earlier run's result, not rerun).

Steps (in order):
  env            versions, git revision, fx_executor path, GPU / CPU load
  ipt            IPT variants (Triton + torch ports) vs npu-model 47b8599 / b97b2f5 and reference_eval's MXU1 chain
  hostops        host binary32 ops (host_math_cc) vs reference_eval host.py on unit inputs
  exhaustive     host_math_cc expf / tanhf / erff / sleef_expf / SiLU on all 2^32 inputs vs C references
                 (SUITE_EXHAUSTIVE=0: the recorded cc1128 step-01 results instead)
  denoise_ref    denoise_step free-running vs stock reference_eval node dumps (05-denoise-ref), every node
  controls       negative controls: the same comparisons against a reference of other inputs must report mismatches
  deploy         denoise_step vs the deploy's own reference: a stock reference_eval dump on the capture inputs under
                 the deployed SelectedDecisions (made once into SUITE_ROOT/refs), routes equality with the
                 selection-only refs, reference reproducibility, packaged inputs
  phase_denoise  served path (PhaseRunner): eager outputs vs expected outputs, CUDA graph replay vs eager across
                 input sets, determinism within a process and across two processes
  prefix_ref     prefix free-running vs the stock reference dumps of frames 030 / 037 / 005 (03-prefix-ref), or
                 PENDING while they run
  phase_prefix   the phase_denoise checks for the prefix (routes from a finished prefix reference, else provisional)
  bench          speed (bench.py) under the GPU timing lock, and the profile
  report         REPORT.md + gates.json (also: python -m fx_executor.tests.suite report RUN_DIR)

Every GPU command runs under `flock SUITE_LOCK` (shared with other users' timing runs) on GPU SUITE_GPU (0).
Locations: SUITE_DEMO (required; the demo-out folder with the cc1128 deploys, references and captured calls),
ATLASCC (or SUITE_ATLASCC; the atlascc-20261128 install root, required by ipt, deploy and prefix_ref; ATLASCC_PY
overrides its atlas-mlir python), NPU_MODEL_GIT (default: this repo's npu_model submodule).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
E = os.environ.get
if not E("SUITE_DEMO"):
    sys.exit("SUITE_DEMO is not set: point it at the demo-out folder that holds the cc1128 deploys, the chiploop calls "
             "and frames and the executor host inputs the suite compares against")
DEMO = Path(E("SUITE_DEMO"))
CC = DEMO / "cc1128"
SUITE_ROOT = Path(E("SUITE_ROOT", str(DEMO / "exactness-suite")))
REFS = SUITE_ROOT / "refs"
NPU_MODEL_GIT = E("NPU_MODEL_GIT", str(REPO / "npu_model"))   # a git checkout with b97b2f5 and 47b8599
LOCK = E("SUITE_LOCK", str(DEMO / ".local-gpu-timing.lock"))
GPU = E("SUITE_GPU", "0")
QAFT_STEP = CC / "01-deploy-qaft_p3-denoise_step/out"
PARENT_STEP = CC / "01-deploy-parent_p3-denoise_step/out"
QAFT_PREFIX = CC / "01-deploy-qaft_p3-prefix/out"
CALLS = DEMO / "chiploop/13-rowmax-gate3/calls"
FRAMES = DEMO / "chiploop/15-rowmax-openloop/frames"
DENOISE_REFS = [
    ("qaft call_00001", QAFT_STEP, CC / "05-denoise-ref/sel-call_00001", CALLS / "call_00001_denoise_step.inputs.npz"),
    ("qaft call_00095 (row max 48.25)", QAFT_STEP, CC / "05-denoise-ref/sel-call_00095",
     CALLS / "call_00095_denoise_step.inputs.npz"),
    ("parent call_00096", PARENT_STEP, CC / "05-denoise-ref/parent-sel-call_00096",
     CALLS / "call_00096_denoise_step.inputs.npz"),
]
PREFIX_FRAMES = ["030", "037", "005"]
PREFIX_REF = CC / "03-prefix-ref"
PREFIX_ROUTES_DUMP = CC / "03-routes/qaft_prefix_routes.json"
DEPLOY_REF = REFS / "qaft-denoise-deploy-capture"
HOST_INPUTS = DEMO / "executor/05-chunk-hostinputs/host_inputs.npz"
RECORDED_EXHAUSTIVE = CC / "02-hostmath"
STEPS = ["env", "ipt", "hostops", "exhaustive", "denoise_ref", "controls", "deploy", "phase_denoise", "prefix_ref",
         "phase_prefix", "bench", "report"]
RUN: Path = Path()


def atlascc_root(required=True):
    """The atlascc-20261128 install root: SUITE_ATLASCC, else ATLASCC."""
    root = E("SUITE_ATLASCC") or E("ATLASCC")
    if not root and required:
        raise RuntimeError("ATLASCC is not set: point it at the atlascc-20261128 install root "
                           "(/path/to/atlascc-20261128, with activate and .atlascc/; SUITE_ATLASCC also works)")
    return Path(root) if root else None


def atlascc_py():
    """atlascc-20261128's atlas-mlir python: ATLASCC_PY, else $ATLASCC/.atlascc/src/atlas-mlir/python."""
    return Path(E("ATLASCC_PY")) if E("ATLASCC_PY") else atlascc_root() / ".atlascc/src/atlas-mlir/python"


# ---------------------------------------------------------------- helpers
def jdump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, default=str))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def gate(step, name, status, words=None, mismatches=None, notes="", **extra):
    return {"step": step, "gate": name, "status": status, "words": words, "mismatches": mismatches, "notes": notes,
            **extra}


def gpu(cmd, log, extra_env=None, lock=True):
    """A GPU command in the vla venv under the shared lock; output to RUN/log."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU, CUDA_DEVICE_ORDER="PCI_BUS_ID", TMPDIR=str(RUN / "tmp"),
               PYTHONPATH=str(REPO), **(extra_env or {}))
    full = (["flock", LOCK] if lock else []) + cmd
    t = time.time()
    with open(RUN / log, "w") as f:
        f.write("$ " + " ".join(map(str, full)) + "\n")
        f.flush()
        rc = subprocess.run(list(map(str, full)), cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    print(f"  [{log}] rc={rc} {time.time() - t:.0f}s", flush=True)
    return rc


def atlascc(cmd, log, home):
    """A command under the atlascc-20261128 install's Python (clean environment, as `atlascc` runs)."""
    Path(home).mkdir(parents=True, exist_ok=True)
    full = ["env", "-i", f"HOME={home}", "PATH=/usr/bin:/bin", "bash", "-c",
            f"source {atlascc_root()}/activate >/dev/null 2>&1; {cmd}"]
    t = time.time()
    with open(log, "w") as f:
        f.write("$ " + cmd + "\n")
        f.flush()
        rc = subprocess.run(full, stdout=f, stderr=subprocess.STDOUT).returncode
    print(f"  [{Path(log).name}] rc={rc} {time.time() - t:.0f}s", flush=True)
    return rc


def py():
    return sys.executable


class Tee:
    """stdout to the terminal and RUN/console.log."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for x in self.streams:
            x.write(s)
        return len(s)

    def flush(self):
        for x in self.streams:
            x.flush()


# ---------------------------------------------------------------- steps
def step_env():
    import torch
    import triton
    import fx_executor
    rev = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    smi = subprocess.run(["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().splitlines()
    cc = atlascc_root(required=False)
    atl = json.loads((cc / "pins").read_text()) if cc and (cc / "pins").is_file() else None
    base = E("SUITE_EXECUTOR_BASE", "5c96334")
    same = subprocess.run(["git", "-C", str(REPO), "diff", "--quiet", base, "--", "fx_executor", ":!fx_executor/tests",
                           ":!fx_executor/README.md"]).returncode == 0
    fpex = REPO / "dependencies/fpex/model/bf16_exp_model.py"
    env = {"repo": str(REPO), "git_rev": rev, "git_dirty_tracked": bool(dirty), "fx_executor": fx_executor.__file__,
           "python": sys.executable, "torch": torch.__version__, "triton": triton.__version__,
           "suite_gpu": GPU, "nvidia_smi": smi, "loadavg": os.getloadavg(), "cpus": os.cpu_count(),
           "atlascc_install": str(cc) if cc else None, "atlascc_pins": atl, "lock": LOCK, "started": time.strftime("%F %T %Z"),
           "executor_base": base, "executor_equals_base": same,
           "fpex_bf16_exp_model_sha256": sha256(fpex) if fpex.is_file() else None}
    jdump(RUN / "env.json", env)
    print(json.dumps({k: env[k] for k in ("git_rev", "git_dirty_tracked", "fx_executor", "torch", "triton")}))
    return []


def step_ipt():
    cc_py = atlascc_py()
    dev = cc_py / "atlas_mlir_native/reference_eval/device.py"
    bundle_dev = QAFT_STEP / "bundle/reference/evaluator/device.py"
    rc = gpu([py(), "-m", "fx_executor.tests.test_ipt_variants"], "ipt.log",
             {"ATLASCC_PY": str(cc_py), "NPU_MODEL_GIT": NPU_MODEL_GIT})
    rows = []
    for line in (RUN / "ipt.log").read_text().splitlines():
        if line.startswith("{"):
            rows.append(json.loads(line))
    cases = [r for r in rows if "case" in r]
    summary = next((r for r in rows if "failures" in r), None)
    out = {"rc": rc, "cases": cases, "summary": summary, "reference_eval_device_py": str(dev),
           "device_py_sha256": sha256(dev),
           "device_py_equals_deploy_bundle_evaluator": bundle_dev.is_file() and sha256(dev) == sha256(bundle_dev)}
    jdump(RUN / "ipt.json", out)
    if not cases or summary is None:
        return [gate("ipt", "IPT variants test", "FAIL", notes=f"no results (rc={rc}); see ipt.log")]
    w = sum(c["words"] for c in cases)
    n = f"{len(cases)} cases (random codes incl. subnormal/NaN/0x7F, Gaussian, ragged K, cancellation to <8-bit totals)"
    sz = sum(c["numba_signed_zero_only"] for c in cases)
    g = []
    for name, key, note in (
            ("IPT b97b2f5 (Triton) vs npu-model b97b2f5 ipt_row", "b97b2f5_mismatch", "the executor's default"),
            ("IPT model47 (Triton) vs npu-model 47b8599 ipt_row", "model47_mismatch", ""),
            ("IPT numba (Triton) vs npu-model b97b2f5 ipt_row", "numba_mismatch",
             f"signed-zero-only differences counted separately: {sz}"),
            ("npu-model b97b2f5 vs reference_eval device.matmul_codes(mxu1), atlascc-20261128", "b97_vs_reference_eval",
             "device.py equals the deploy bundle's evaluator copy: " + str(out["device_py_equals_deploy_bundle_evaluator"]))):
        bad = sum(c[key] for c in cases)
        g.append(gate("ipt", name, "PASS" if bad == 0 and rc == 0 else "FAIL", w, bad, (note + "; " if note else "") + n))
    tvt = sum(c[f"{v}_triton_vs_torch"] for c in cases for v in ("model47", "b97b2f5", "numba"))
    g.append(gate("ipt", "IPT Triton kernel vs torch port (3 variants)", "PASS" if tvt == 0 and rc == 0 else "FAIL",
                  3 * w, tvt))
    return g


def step_hostops():
    d = RUN / "hostops"
    d.mkdir()
    rules = QAFT_STEP / "target-rules.json"
    subprocess.run([py(), "-m", "fx_executor.tests.hostops_cc", "gen", str(d / "inputs.npz")], cwd=REPO, check=True)
    rc = atlascc(f"python3 -B {REPO}/fx_executor/tests/hostops_cc_ref.py {d}/inputs.npz {d}/ref.npz {rules}",
                 d / "ref.log", d / "home")
    if rc:
        return [gate("hostops", "host binary32 ops vs reference_eval host.py", "FAIL", notes="reference side failed")]
    rc = gpu([py(), "-m", "fx_executor.tests.hostops_cc", "compare", d / "inputs.npz", d / "ref.npz", d / "result.json"],
             "hostops/compare.log")
    if not (d / "result.json").is_file():
        return [gate("hostops", "host binary32 ops vs reference_eval host.py", "FAIL", notes="GPU side failed")]
    r = json.loads((d / "result.json").read_text())
    names = {"softmax": "softmax (f32, masked band, empty row, flat row)", "silu": "SiLU (SLEEF expf)",
             "gelu": "GELU tanh", "gelu_none": "GELU erf", "ln": "layer_norm BF16 affine", "ln2": "layer_norm BF16 no affine",
             "mean": "mean (torch f32 order) 50x720", "mean2": "mean (torch f32 order) 177x960", "rsqrt": "rsqrt f32"}
    return [gate("hostops", "host op vs reference_eval host.py: " + names.get(k, k),
                 "PASS" if v["shape_equal"] and v["mismatches"] == 0 else "FAIL", v["words"], v["mismatches"])
            for k, v in r["ops"].items()]


def step_exhaustive():
    if E("SUITE_EXHAUSTIVE", "1") == "0":
        g = []
        for f, p in (("expf", "exhaustive_expf_f64round.json"), ("tanhf", "exhaustive_tanhf_f64round.json"),
                     ("erff", "exhaustive_erff_f64round.json"), ("sleef_expf", "exhaustive_sleef_expf_gpu_vs_c.json"),
                     ("silu", "exhaustive_silu_gpu_vs_c.json")):
            r = json.loads((RECORDED_EXHAUSTIVE / p).read_text())
            g.append(gate("exhaustive", f"exhaustive 2^32: {f}", "RECORDED", r["inputs"], r["mismatches"],
                          f"recorded {RECORDED_EXHAUSTIVE / p}"))
        return g
    d = RUN / "exhaustive"
    d.mkdir()
    hm = QAFT_STEP / "host-math/x86"
    lib = d / "libexhaustive_cc.so"
    receipt = json.loads((hm / "build-receipt.json").read_text())
    cmd = ["gcc", "-O2", "-std=gnu11", "-fno-fast-math", "-ffp-contract=off", "-fopenmp", "-fPIC", "-shared",
           "-o", str(lib), str(REPO / "fx_executor/tests/exhaustive_cc.c"), str(hm / "libmerlin-host-math.a"), "-lm"]
    subprocess.run(cmd, check=True)
    build = {"cmd": cmd, "archive_sha256": sha256(hm / "libmerlin-host-math.a"),
             "receipt_archive_sha256": receipt.get("archive_sha256"), "lib_sha256": sha256(lib)}
    jdump(d / "build.json", build)
    omp = E("SUITE_OMP_THREADS", "8")
    rc = gpu([py(), "-m", "fx_executor.tests.exhaustive_cc", lib, d / "result.json"], "exhaustive/run.log",
             {"OMP_NUM_THREADS": omp})
    if not (d / "result.json").is_file():
        return [gate("exhaustive", "exhaustive 2^32 host math", "FAIL", notes=f"rc={rc}; see exhaustive/run.log")]
    r = json.loads((d / "result.json").read_text())
    arch_ok = build["archive_sha256"] == build["receipt_archive_sha256"]
    ref = {"expf": "merlin host-math cr_expf (deploy's x86 build)", "tanhf": "merlin host-math cr_tanhf",
           "erff": "merlin host-math cr_erff", "sleef_expf": "C transcription of host.py _sleef_expf",
           "silu": "C transcription of host.py SiLU"}
    return [gate("exhaustive", f"exhaustive 2^32: {f['candidate'].split('.')[-1]} vs {ref[f['function']]}",
                 "PASS" if f["mismatches"] == 0 and (arch_ok or "sleef" in f["function"] or f["function"] == "silu")
                 else "FAIL", f["inputs"], f["mismatches"],
                 f"NaN policy {f['nan_policy']}; {f['seconds']:.0f} s"
                 + ("" if arch_ok else "; host-math archive differs from its build receipt"))
            for f in r["functions"]]


def folded_ids(capture):
    """Trace node ids that functionalize folds away (RoPE empty_like / slice / copy_), with their targets."""
    from fx_executor.functionalize import functionalize
    trace = json.loads((Path(capture) / "frontend-trace.json").read_text())["graphs"]["quantized"]["nodes"]
    new, _ = functionalize(trace)
    keep = {n["id"] for n in new}
    return {n["id"]: n.get("target") for n in trace if n["id"] not in keep}


def verify_gate(step, name, vjson, capture, ref_dir):
    """Zero mismatches, no problems, no executor error; the reference entries not compared are exactly the nodes
    functionalize folds (RoPE buffer empty_like / slice / copy_), whose every reader is compared."""
    if not Path(vjson).is_file():
        return gate(step, name, "FAIL", notes="verify produced no JSON")
    v = json.loads(Path(vjson).read_text())
    ref_ids = set(json.loads((Path(ref_dir) / "index.json").read_text()))
    folded = folded_ids(capture)
    expect_missing = {i for i in ref_ids if i in folded}
    targets = sorted({folded[i] for i in expect_missing})
    missing_ok = v["reference_entries_not_compared"] == len(expect_missing) and set(v["missing_sample"]) <= expect_missing
    refusal = v.get("reference_status") == "REFUSED"
    ok = v["mismatched_words"] == 0 and v["problems"] == 0 and missing_ok and (
        (refusal and v.get("refusal_agreement")) or (not refusal and v.get("executor_error") is None))
    notes = (f"{v['nodes_compared']} nodes; {v['reference_entries_not_compared']} reference entries not compared "
             f"= functionalize-folded {', '.join(t.split('.')[1] for t in targets)}" if expect_missing else
             f"{v['nodes_compared']} nodes; every reference entry compared")
    if refusal:
        notes += f"; reference REFUSED at {v.get('reference_refusal')}, executor agrees: {v.get('refusal_agreement')}"
    if v.get("executor_error") and not refusal:
        notes += f"; executor error: {v['executor_error']}"
    if not missing_ok:
        notes += f"; UNEXPLAINED uncompared entries (expected {len(expect_missing)})"
    split = v.get("split", {})
    if split.get("diagnostic_only", {}).get("nodes"):
        notes += f"; diagnostic-only nodes: {split['diagnostic_only']['nodes']}"
    return gate(step, name, "PASS" if ok else "FAIL", v["words_compared"], v["mismatched_words"], notes,
                verify_json=str(vjson), nodes=v["nodes_compared"], run_seconds=v.get("run_seconds"))


def step_denoise_ref():
    d = RUN / "denoise_ref"
    d.mkdir()
    g = []
    for name, deploy, ref, inputs in DENOISE_REFS:
        tag = ref.name
        out = d / f"verify-{tag}.json"
        gpu([py(), "-m", "fx_executor.verify", "run", deploy / "capture", ref, out, "--inputs", inputs,
             "--program", "cc1128"], f"denoise_ref/verify-{tag}.log")
        g.append(verify_gate("denoise_ref", f"denoise_step free-running vs stock reference_eval: {name}", out,
                             deploy / "capture", ref))
    return g


def step_controls():
    """Negative controls: the same comparisons fed a reference that does not belong to the inputs must fail."""
    d = RUN / "controls"
    d.mkdir()
    name, deploy, _, inputs = DENOISE_REFS[0]
    wrong = DENOISE_REFS[1][2]
    out = d / "verify-call_00001-inputs-vs-call_00095-reference.json"
    gpu([py(), "-m", "fx_executor.verify", "run", deploy / "capture", wrong, out, "--inputs", inputs,
         "--program", "cc1128"], "controls/verify-swapped.log")
    v = json.loads(out.read_text()) if out.is_file() else None
    g = [gate("controls", "negative control: call_00001 inputs vs call_00095's stock reference must mismatch",
              "PASS" if v and v["mismatched_words"] > 0 else "FAIL", v and v["words_compared"],
              v and v["mismatched_words"], "PASS = the comparison detects the wrong reference"
              + (f"; first bad node {v['first_bad']['id']} ({v['first_bad']['kind']})" if v and v.get("first_bad") else ""))]
    cfg = {"phase": "denoise_step", "capture": str(deploy / "capture"), "routes": str(DENOISE_REFS[0][2] / "routes.json"),
           "program": "cc1128", "repeats": 1,
           "sets": [{"name": "call_00001", "inputs": str(inputs), "expected": [str(wrong / "expected.npz")]}]}
    jdump(d / "swapped.config.json", cfg)
    gpu([py(), "-m", "fx_executor.tests.phase_checks", d / "swapped.config.json", d / "swapped.json"],
        "controls/phase-swapped.log")
    r = json.loads((d / "swapped.json").read_text()) if (d / "swapped.json").is_file() else None
    e = r["sets"]["call_00001"]["expected"][0] if r else {}
    g.append(gate("controls", "negative control: call_00001 output vs call_00095's expected output must mismatch",
                  "PASS" if (e.get("mismatches") or 0) > 0 else "FAIL", e.get("words"), e.get("mismatches"),
                  "PASS = the output comparison detects the wrong expected file"))
    return g


def ensure_deploy_ref():
    """Stock reference_eval on the deploy capture's own inputs under the deployed SelectedDecisions (made once)."""
    if (DEPLOY_REF / "record.json").is_file():
        return
    REFS.mkdir(parents=True, exist_ok=True)
    atlascc(f"python3 -B {REPO}/fx_executor/refeval/run_ref_cc.py {QAFT_STEP} {DEPLOY_REF}",
            REFS / f"{DEPLOY_REF.name}.log", REFS / "home")


ROUTE_FIELDS = ("target", "execution", "selected_routes", "softmax", "stages", "stage_routes", "input_free")


def routes_diff(a_path, b_path):
    a, b = json.loads(Path(a_path).read_text()), json.loads(Path(b_path).read_text())
    keys = set(a) | set(b)
    diff = [k for k in sorted(keys) if {f: a.get(k, {}).get(f) for f in ROUTE_FIELDS}
            != {f: b.get(k, {}).get(f) for f in ROUTE_FIELDS}]
    return len(keys), diff


def step_deploy():
    d = RUN / "deploy"
    d.mkdir()
    ensure_deploy_ref()
    g = []
    rec = json.loads((DEPLOY_REF / "record.json").read_text())
    out = d / "verify-deploy-capture.json"
    gpu([py(), "-m", "fx_executor.verify", "run", QAFT_STEP / "capture", DEPLOY_REF, out, "--program", "cc1128"],
        "deploy/verify-deploy-capture.log")
    g.append(verify_gate("deploy", "denoise_step free-running vs stock reference_eval under the deployed "
                         "SelectedDecisions (capture inputs)", out, QAFT_STEP / "capture", DEPLOY_REF))
    n, diff = routes_diff(DEPLOY_REF / "routes.json", DENOISE_REFS[0][2] / "routes.json")
    g.append(gate("deploy", "routes: deployed SelectedDecisions == selection-only plan of the 05 references",
                  "PASS" if not diff else "FAIL", None, None, f"{n:,} nodes, {len(diff)} differ in target, execution, "
                  "selected routes, softmax declaration, stages or compile-time-constant flag"
                  + (f"; first differing {diff[:3]}" if diff else "")))
    # the deploy's reference stage, its packaged copy and this dump: same expected words
    exp = [QAFT_STEP / "reference/expected.npz", QAFT_STEP / "bundle/reference/expected.npz", DEPLOY_REF / "expected.npz"]
    arrs = [np.load(p) for p in exp if p.is_file()]
    words = bad = 0
    for z in arrs[1:]:
        for k in arrs[0].files:
            words += arrs[0][k].size
            bad += int(np.count_nonzero(arrs[0][k] != z[k])) if arrs[0][k].shape == z[k].shape else arrs[0][k].size
    g.append(gate("deploy", "reference reproducibility: deploy reference stage == packaged bundle reference == "
                  "this stock dump (expected outputs)", "PASS" if bad == 0 and len(arrs) == 3 else "FAIL", words, bad,
                  f"stock dump {rec['seconds']:.0f} s CPU, status {rec['status']}"))
    # packaged inputs (bundle/inputs/input_NNN.bin) == the capture inputs' raw words
    cap = np.load(QAFT_STEP / "capture/inputs.npz")
    trace = json.loads((QAFT_STEP / "capture/frontend-trace.json").read_text())["graphs"]["quantized"]["nodes"]
    users = [n for n in trace if n["op"] == "placeholder" and n.get("input_kind") == "USER_INPUT"]
    words = bad = 0
    for i, n in enumerate(users):
        raw = np.ascontiguousarray(cap[f"in{i}"])
        if n["results"][0]["dtype"] == "bfloat16":
            raw = (raw.view(np.uint32) >> 16).astype(np.uint16)
        b = np.frombuffer((QAFT_STEP / f"bundle/inputs/input_{i:03d}.bin").read_bytes(), raw.dtype)
        words += raw.size
        bad += int(np.count_nonzero(b != raw.reshape(-1))) if b.size == raw.size else raw.size
    g.append(gate("deploy", "packaged bundle inputs == capture inputs (raw words)", "PASS" if bad == 0 else "FAIL",
                  words, bad, f"{len(users)} inputs"))
    status = QAFT_STEP / "deploy-status.json"
    jdump(d / "deploy_state.json", {"deploy_status": json.loads(status.read_text()) if status.is_file() else
                                    "deploy-status.json not written yet (deploy still running)",
                                    "check_json": json.loads((QAFT_STEP / "check.json").read_text())
                                    if (QAFT_STEP / "check.json").is_file() else None})
    return g


def phase_rows(step, label, res_a, res_b, routes_note=""):
    """Gate rows from two phase_checks runs (processes A and B)."""
    g = []
    for name, row in res_a["sets"].items():
        for e in row["expected"]:
            if e.get("missing"):
                continue
            ok = e.get("mismatches") == 0 and not e.get("problem")
            g.append(gate(step, f"{label} eager output vs expected [{name}]: {e['file']}", "PASS" if ok else "FAIL",
                          e.get("words"), e.get("mismatches"), (e.get("problem") or "") + routes_note))
    seq = res_a["graph_sequence"]
    order = " -> ".join(s["set"] for s in seq)
    c = res_a["checks"]
    g.append(gate(step, f"{label} CUDA graph replay == eager", "PASS" if c["graph_ok"] else "FAIL", c["graph_words"],
                  c["graph_mismatches"], f"one graph captured on {seq[0]['set']}, replayed: {order}" + routes_note))
    reps = res_a["repeats"]
    g.append(gate(step, f"{label} determinism within a process", "PASS" if c["determinism_ok"] else "FAIL",
                  sum(r["output_words"] for r in res_a["sets"].values()) * reps * 2, None,
                  f"{reps} eager runs + graph replays per set, all output sha256 equal" + routes_note))
    if res_b is not None:
        same = all(res_a["sets"][n]["eager_sha256"][:1] == res_b["sets"][n]["eager_sha256"][:1]
                   for n in res_a["sets"]) and [s.get("sha256") for s in seq] == \
            [s.get("sha256") for s in res_b["graph_sequence"]]
        g.append(gate(step, f"{label} determinism across processes (second run byte-identical)",
                      "PASS" if same else "FAIL", sum(r["output_words"] for r in res_a["sets"].values()), None,
                      "eager and graph output sha256 of process B equal process A's" + routes_note))
    for n, r in c["eager_refusals"].items():
        g.append(gate(step, f"{label} eager refusal [{n}]", "FAIL", notes=json.dumps(r)))
    return g


def run_phase_checks(step, cfg, tag):
    d = RUN / step
    d.mkdir(exist_ok=True)
    jdump(d / f"{tag}.config.json", cfg)
    res = []
    for proc in ("A", "B"):
        gpu([py(), "-m", "fx_executor.tests.phase_checks", d / f"{tag}.config.json", d / f"{tag}.{proc}.json"],
            f"{step}/{tag}.{proc}.log")
        p = d / f"{tag}.{proc}.json"
        res.append(json.loads(p.read_text()) if p.is_file() else None)
    return res


def step_phase_denoise():
    sets = [{"name": "capture inputs", "inputs": None,
             "expected": [str(QAFT_STEP / "reference/expected.npz"), str(QAFT_STEP / "bundle/reference/expected.npz"),
                          str(DEPLOY_REF / "expected.npz")]},
            {"name": "call_00001", "inputs": str(DENOISE_REFS[0][3]), "expected": [str(DENOISE_REFS[0][2] / "expected.npz")]},
            {"name": "call_00095", "inputs": str(DENOISE_REFS[1][3]), "expected": [str(DENOISE_REFS[1][2] / "expected.npz")]}]
    cfg = {"phase": "denoise_step", "capture": str(QAFT_STEP / "capture"),
           "routes": str(DEPLOY_REF / "routes.json") if (DEPLOY_REF / "routes.json").is_file()
           else str(DENOISE_REFS[0][2] / "routes.json"), "program": "cc1128", "repeats": 3, "sets": sets}
    a, b = run_phase_checks("phase_denoise", cfg, "denoise_step")
    if a is None:
        return [gate("phase_denoise", "denoise_step phase checks", "FAIL", notes="phase_checks failed; see logs")]
    return phase_rows("phase_denoise", "denoise_step", a, b)


def prefix_refs():
    """[(frame, ref dir, inputs, state)] with state EXPECTED / REFUSED / CRASHED / RUNNING / MISSING."""
    out = []
    for f in PREFIX_FRAMES:
        ref = PREFIX_REF / f"qaft_frame{f}"
        inputs = FRAMES / f"frame_{f}_prefix.inputs.npz"
        if (ref / "record.json").is_file():
            state = json.loads((ref / "record.json").read_text())["status"]
        else:
            running = subprocess.run(["pgrep", "-f", f"run_ref_cc.py .*{ref}"], capture_output=True).returncode == 0
            state = "RUNNING" if running else "MISSING"
        out.append((f, ref, inputs, state))
    return out


def step_prefix_ref():
    d = RUN / "prefix_ref"
    d.mkdir()
    g = []
    for f, ref, inputs, state in prefix_refs():
        name = f"prefix free-running vs stock reference_eval: frame {f}"
        if state in ("RUNNING", "MISSING"):
            g.append(gate("prefix_ref", name, "PENDING", notes=f"stock reference {state.lower()} ({ref}); rerun the "
                          "suite (or --only prefix_ref,phase_prefix,report) once record.json appears"))
            continue
        if state == "CRASHED":
            r = json.loads((ref / "record.json").read_text())
            g.append(gate("prefix_ref", name, "FAIL", notes=f"stock reference CRASHED: {r.get('reason')}"))
            continue
        out = d / f"verify-frame{f}.json"
        gpu([py(), "-m", "fx_executor.verify", "run", QAFT_PREFIX / "capture", ref, out, "--inputs", inputs,
             "--program", "cc1128"], f"prefix_ref/verify-frame{f}.log")
        g.append(verify_gate("prefix_ref", name, out, QAFT_PREFIX / "capture", ref))
    return g


def prefix_routes():
    """A finished prefix reference's routes.json, else provisional routes from the selection dump (03-routes): the
    nodes node_rules refuses without the evaluator's input_free proof (attention-mask constructors) as
    compile_time_constant host ops, as reference_eval places input-free nodes. -> (path, provisional)."""
    for f, ref, _, state in prefix_refs():
        if state in ("EXPECTED", "REFUSED") and (ref / "routes.json").is_file():
            return ref / "routes.json", False
    routes = json.loads(PREFIX_ROUTES_DUMP.read_text())
    for k, v in routes.items():
        if "error" in v and v["target"] not in ("aten.empty_like.default", "aten.copy_.default"):
            routes[k] = {"target": v["target"], "execution": "host", "selected_routes": ["compile_time_constant"],
                         "provisional": True}
    p = RUN / "prefix-routes-provisional.json"
    jdump(p, routes)
    return p, True


def step_phase_prefix():
    routes, provisional = prefix_routes()
    sets = []
    for f, ref, inputs, state in prefix_refs():
        sets.append({"name": f"frame_{f}", "inputs": str(inputs),
                     "expected": [str(ref / "expected.npz")] if state == "EXPECTED" else []})
    cfg = {"phase": "prefix", "capture": str(QAFT_PREFIX / "capture"), "routes": str(routes), "program": "cc1128",
           "repeats": 2, "sets": sets}
    a, b = run_phase_checks("phase_prefix", cfg, "prefix")
    note = " [PROVISIONAL routes: no prefix reference finished]" if provisional else ""
    if a is None:
        return [gate("phase_prefix", "prefix phase checks", "FAIL", notes="phase_checks failed; see logs" + note)]
    g = phase_rows("phase_prefix", "prefix", a, b, note)
    if not provisional:
        prov = json.loads(PREFIX_ROUTES_DUMP.read_text())
        ref_routes = json.loads(Path(routes).read_text())
        diff = [k for k, v in prov.items() if "error" not in v and any(
            v.get(f) != ref_routes.get(k, {}).get(f) for f in ("execution", "selected_routes"))]
        jdump(RUN / "phase_prefix/routes_vs_selection_dump.json", {"differing": diff})
    return g


def step_bench():
    routes, provisional = prefix_routes()
    cfg = {"prefix_capture": str(QAFT_PREFIX / "capture"), "prefix_routes": str(routes),
           "prefix_routes_provisional": provisional,
           "prefix_inputs": str(FRAMES / f"frame_{PREFIX_FRAMES[0]}_prefix.inputs.npz"),
           "step_capture": str(QAFT_STEP / "capture"),
           "step_routes": str(DEPLOY_REF / "routes.json") if (DEPLOY_REF / "routes.json").is_file()
           else str(DENOISE_REFS[0][2] / "routes.json"),
           "host_inputs": str(HOST_INPUTS), "repeats": int(E("SUITE_REPEATS", "7")), "warmup": 2,
           "gpu_index": int(GPU), "profile": True}
    d = RUN / "bench"
    d.mkdir()
    jdump(d / "config.json", cfg)
    rc = gpu([py(), "-m", "fx_executor.tests.bench", d / "config.json", d], "bench/bench.log")
    if not (d / "bench.json").is_file():
        return [gate("bench", "chunk CUDA graph == eager (final x)", "FAIL", notes=f"bench failed rc={rc}")]
    b = json.loads((d / "bench.json").read_text())
    c = b["chunk_graph_equals_eager"]
    return [gate("bench", "chunk (prefix + 10 denoise, f32 Euler on GPU): CUDA graph == eager, final x",
                 "PASS" if c["mismatches"] == 0 else "FAIL", c["words"], c["mismatches"],
                 "x sha256 " + c["x_sha256"][:16] + (" [PROVISIONAL prefix routes]" if provisional else ""))]


# ---------------------------------------------------------------- report
def fmt_int(v):
    return "" if v is None else f"{v:,}"


def report(run: Path):
    from fx_executor.tests.suite_report import write_report
    gates = []
    for p in sorted(run.glob("gates-*.json")):
        gates += json.loads(p.read_text())
    order = {s: i for i, s in enumerate(STEPS)}
    gates.sort(key=lambda g: order.get(g["step"], 99))
    jdump(run / "gates.json", gates)
    write_report(run, gates)
    return gates


def main():
    global RUN
    args = sys.argv[1:]
    if args and args[0] == "report":
        report(Path(args[1]))
        return 0
    RUN = Path(args[0]).resolve()
    only = skip = None
    if "--only" in args:
        only = set(args[args.index("--only") + 1].split(","))
    if "--skip" in args:
        skip = set(args[args.index("--skip") + 1].split(","))
    if RUN.exists():
        sys.exit(f"{RUN} exists: outputs are never overwritten, pick a new RUN_DIR")
    (RUN / "tmp").mkdir(parents=True)
    sys.stdout = Tee(sys.stdout, open(RUN / "console.log", "a"))
    t0 = time.time()
    for s in STEPS:
        if s == "report" or (only and s not in only) or (skip and s in skip):
            continue
        print(f"== {s}", flush=True)
        t = time.time()
        try:
            rows = globals()[f"step_{s}"]()
        except Exception as e:  # noqa: BLE001 - a crashed step is a failed gate, the rest still run
            import traceback
            traceback.print_exc()
            rows = [gate(s, f"{s} step", "FAIL", notes=f"step crashed: {type(e).__name__}: {e}")]
        for r in rows:
            r["step_seconds"] = round(time.time() - t, 1)
            print(f"   {r['status']:8s} {r['gate']}  words={fmt_int(r['words'])} mismatches={fmt_int(r['mismatches'])}",
                  flush=True)
        jdump(RUN / f"gates-{STEPS.index(s):02d}-{s}.json", rows)
    gates = report(RUN)
    bad = [g for g in gates if g["status"] == "FAIL"]
    print(f"== done in {time.time() - t0:.0f} s: {sum(g['status'] == 'PASS' for g in gates)} PASS, {len(bad)} FAIL, "
          f"{sum(g['status'] == 'PENDING' for g in gates)} PENDING, {sum(g['status'] == 'RECORDED' for g in gates)} "
          f"RECORDED; report {RUN / 'REPORT.md'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
