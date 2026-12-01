"""
3D GPU smoke test for the HPS_CHUNK_MEM leaf-batch sizing (commit c75fb9b).

get_DtN_chunksize sizes each GPU leaf batch from the memory it thinks is free:
  HPS_CHUNK_MEM=reserved  (default) PyTorch's idle cached pool only
  HPS_CHUNK_MEM=free      also the device's free memory (x 0.8)
Both are read at import time, so every (p, n, mode) case runs in a fresh child
process. That also gives each case a cold caching allocator, which is what
'reserved' mode depends on.

Each child, on a Poisson problem on [0,1]^3 with n^3 leaves of order p, times
the three batched leaf phases of get_DtNs on the GPU:
  build        leaf DtN maps (what sparse assembly calls)
  reduce_body  condensed body load, f = sin(pi x) sin(pi y) sin(pi z)
  solve        leaf interior solves, given the exact trace of the Green's
               function u = 1/|x - x0| (x0 outside the cube) on every leaf face
It records the chunk sizes used (HPS_CHUNK_LOG), peak GPU memory, any OOM, the
max interior error of the leaf solve against u, and a sample of 8 leaves of
each phase's output, so the parent can check that both modes give the same
numbers. No global sparse factorization is done: the commit does not touch it.

Usage (from the hpsmultidomain repo root, CUDA env):
  python test/smoke_chunk_mem_3d.py                 # default sweep
  python test/smoke_chunk_mem_3d.py --cases 8:4 12:8 --reps 2
Results: a table on stdout plus results.csv / results.json in --outdir.
This file is not collected by pytest (no test_ prefix): it needs a GPU.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PHASES = ("build", "reduce_body", "solve")
MODES = ("reserved", "free")

# p : leaf counts per dimension. p = 16 (q = 14) is a control: get_DtN_chunksize
# forces chunk = 1 there for d = 3, so the two modes should match exactly.
DEFAULT_CASES = [(8, 4), (8, 8), (8, 12), (8, 16),
                 (10, 4), (10, 8), (10, 12),
                 (12, 4), (12, 8), (12, 12),
                 (14, 4), (14, 8),
                 (16, 4), (16, 8)]


# ----------------------------------------------------------------------------
# child: one (p, n, mode) case
# ----------------------------------------------------------------------------
def run_worker(p, n, outdir):
    import torch
    from hpsmultidomain import pdo
    from hpsmultidomain import hps_parallel_leaf_ops as leaf_ops
    from hpsmultidomain.built_in_funcs import uu_dir_func_greens
    from hpsmultidomain.domain_driver import Domain_Driver
    from hpsmultidomain.geom import BoxGeometry

    torch.set_default_dtype(torch.double)
    dev = torch.device("cuda")
    mode = leaf_ops.CHUNK_MEM
    rec = dict(p=p, n=n, mode=mode, nboxes=n**3, status="ok",
               gpu=torch.cuda.get_device_name(0))

    # Load the cuSOLVER/cuBLAS kernels on a tiny batch so the first timed phase
    # is not charged for library start-up, while leaving the pool almost empty.
    x = torch.randn(2, 8, 8, device=dev)
    torch.linalg.solve(x, x)
    del x
    torch.cuda.synchronize()

    box = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    a = np.full(3, 1.0 / (2 * n))
    op = pdo.PDO_3d(pdo.ones, pdo.ones, pdo.ones)
    dd = Domain_Driver(BoxGeometry(box), op, 0, a, p=p, d=3)
    hps = dd.hps
    if hps.interpolate:
        raise RuntimeError("expected the drop-corner route (no mixed terms)")

    center = torch.tensor([-1.1, 1.0, 1.2])
    exact = lambda xx: uu_dir_func_greens(3, xx, 0, center=center)
    body = lambda xx: (torch.sin(np.pi * xx[:, 0]) * torch.sin(np.pi * xx[:, 1])
                       * torch.sin(np.pi * xx[:, 2])).unsqueeze(-1)
    sample = np.unique(np.linspace(0, n**3 - 1, 8).astype(int))
    Jc = np.asarray(hps.H.JJ.Jc)
    np_leaf = int(np.prod(hps.p))
    samples = {}

    def timed(phase, fn):
        leaf_ops.CHUNK_LOG.clear()
        torch.cuda.reset_peak_memory_stats(0)
        torch.cuda.synchronize()
        tic = time.perf_counter()
        try:
            out = fn()
            torch.cuda.synchronize()
        except torch.cuda.OutOfMemoryError as e:
            rec["status"] = "OOM in " + phase
            rec[phase + "_error"] = str(e).splitlines()[0]
            return None
        rec[phase + "_time"] = time.perf_counter() - tic
        chunks = [c for m, c in leaf_ops.CHUNK_LOG if m == phase]
        rec[phase + "_nchunks"] = len(chunks)
        rec[phase + "_chunk_first"] = chunks[0] if chunks else None
        rec[phase + "_chunk_max"] = max(chunks) if chunks else None
        rec[phase + "_chunk_median"] = float(np.median(chunks)) if chunks else None
        rec[phase + "_peak_alloc_GB"] = torch.cuda.max_memory_allocated(0) / 1e9
        rec[phase + "_peak_reserved_GB"] = torch.cuda.max_memory_reserved(0) / 1e9
        return out

    try:
        DtN = timed("build", lambda: hps.get_DtNs(dev, "build"))
        if DtN is not None:
            samples["build"] = DtN[sample].numpy()
            del DtN

        hb = timed("reduce_body", lambda: hps.get_DtNs(dev, "reduce_body", ff_body_func=body))
        if hb is not None:
            samples["reduce_body"] = hb[sample].cpu().numpy()
            del hb

        uu_trace = exact(hps.xx_active)
        sol = timed("solve", lambda: hps.solve(dev, uu_trace)[0])
        if sol is not None:
            sol = sol.reshape(n**3, np_leaf, -1)
            samples["solve"] = sol[sample].numpy()
            uu = exact(hps.grid_xx.reshape(-1, 3)).reshape(n**3, np_leaf, -1)
            err = (sol[:, Jc] - uu[:, Jc]).abs().max() / uu[:, Jc].abs().max()
            rec["solve_rel_err"] = float(err)
    except Exception as e:  # anything else: report it, do not hide it
        rec["status"] = "error: %s: %s" % (type(e).__name__, str(e).splitlines()[0])

    tag = "p%d_n%d_%s" % (p, n, mode)
    np.savez(Path(outdir) / ("samples_" + tag + ".npz"), **samples)
    print("RESULT " + json.dumps(rec), flush=True)


# ----------------------------------------------------------------------------
# parent: sweep, compare, report
# ----------------------------------------------------------------------------
def spawn(p, n, mode, outdir, timeout):
    env = dict(os.environ, HPS_CHUNK_MEM=mode, HPS_CHUNK_LOG="1")
    cmd = [sys.executable, __file__, "--worker", "--p", str(p), "--n", str(n),
           "--outdir", str(outdir)]
    try:
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return dict(p=p, n=n, mode=mode, status="timeout")
    for line in r.stdout.splitlines():
        if line.startswith("RESULT "):
            rec = json.loads(line[7:])
            # The caching allocator logs a warning when cudaMalloc fails, then frees
            # its cached blocks and retries. A case that recovers still reports
            # "ok", so count these near-misses separately.
            rec["alloc_oom_retries"] = r.stderr.count("memory allocation failed with OOM")
            return rec
    tail = (r.stderr or r.stdout).strip().splitlines()[-3:]
    return dict(p=p, n=n, mode=mode, status="crashed (rc=%d): %s" % (r.returncode, " | ".join(tail)))


def max_rel_diff(outdir, p, n):
    """Max over phases of max|A_res - A_free| / max|A_res| on the sampled leaves."""
    try:
        A = np.load(Path(outdir) / ("samples_p%d_n%d_reserved.npz" % (p, n)))
        B = np.load(Path(outdir) / ("samples_p%d_n%d_free.npz" % (p, n)))
    except FileNotFoundError:
        return None
    diffs = [np.abs(A[k] - B[k]).max() / max(np.abs(A[k]).max(), 1e-300)
             for k in PHASES if k in A.files and k in B.files]
    return float(max(diffs)) if diffs else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--p", type=int)
    ap.add_argument("--n", type=int)
    ap.add_argument("--cases", nargs="*", help="p:n pairs (default: the built-in sweep)")
    ap.add_argument("--reps", type=int, default=1,
                    help="fresh processes per (case, mode); the fastest is reported")
    ap.add_argument("--timeout", type=float, default=1800, help="seconds per child")
    ap.add_argument("--outdir", default="output/smoke_chunk_mem_3d")
    args = ap.parse_args()
    Path(args.outdir).mkdir(parents=True, exist_ok=True)

    if args.worker:
        run_worker(args.p, args.n, args.outdir)
        return

    cases = DEFAULT_CASES if not args.cases else \
        [tuple(int(v) for v in c.split(":")) for c in args.cases]
    rows = []
    for p, n in cases:
        best = {}
        for mode in MODES:
            for _ in range(args.reps):
                rec = spawn(p, n, mode, args.outdir, args.timeout)
                old = best.get(mode)
                if old is None or (rec["status"] == "ok" and
                                   (old["status"] != "ok" or rec.get("build_time", 1e9) < old.get("build_time", 1e9))):
                    best[mode] = rec
        res, fre = best["reserved"], best["free"]
        row = dict(p=p, n=n, nboxes=n**3, status_reserved=res["status"], status_free=fre["status"],
                   max_rel_diff=max_rel_diff(args.outdir, p, n),
                   solve_rel_err=fre.get("solve_rel_err", res.get("solve_rel_err")),
                   oom_retries_reserved=res.get("alloc_oom_retries"),
                   oom_retries_free=fre.get("alloc_oom_retries"))
        for ph in PHASES:
            tr, tf = res.get(ph + "_time"), fre.get(ph + "_time")
            row[ph + "_t_reserved"] = tr
            row[ph + "_t_free"] = tf
            row[ph + "_speedup"] = tr / tf if tr and tf else None
            row[ph + "_chunk_reserved"] = res.get(ph + "_chunk_median")
            row[ph + "_chunk_free"] = fre.get(ph + "_chunk_median")
            row[ph + "_peakGB_reserved"] = res.get(ph + "_peak_reserved_GB")
            row[ph + "_peakGB_free"] = fre.get(ph + "_peak_reserved_GB")
        rows.append(row)
        f = lambda v, s="%.3g": "-" if v is None else s % v
        print("p=%2d n=%2d (%5d leaves) [%s / %s]  diff=%s  err=%s  allocator OOM retries %s / %s" % (
            p, n, n**3, res["status"], fre["status"], f(row["max_rel_diff"], "%.1e"),
            f(row["solve_rel_err"], "%.1e"), f(row["oom_retries_reserved"], "%d"),
            f(row["oom_retries_free"], "%d")), flush=True)
        for ph in PHASES:
            print("    %-11s  t %8s -> %8s s  (x%s)   median chunk %6s -> %6s   peak reserved %6s -> %6s GB" % (
                ph, f(row[ph + "_t_reserved"]), f(row[ph + "_t_free"]), f(row[ph + "_speedup"], "%.2f"),
                f(row[ph + "_chunk_reserved"], "%g"), f(row[ph + "_chunk_free"], "%g"),
                f(row[ph + "_peakGB_reserved"], "%.2f"), f(row[ph + "_peakGB_free"], "%.2f")), flush=True)

    with open(Path(args.outdir) / "results.json", "w") as fh:
        json.dump(rows, fh, indent=1)
    with open(Path(args.outdir) / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if r["status_reserved"] != "ok" or r["status_free"] != "ok"]
    print("\n%d cases, %d with a failure; results in %s" % (len(rows), len(bad), args.outdir))


if __name__ == "__main__":
    main()
