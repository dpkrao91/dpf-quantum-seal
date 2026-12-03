"""Experiment 12 (I): the v2 seal against real deepfakes, on the frame cache
that Experiment D (exp9_extract_frames) wrote for FaceForensics++ and Celeb-DF.

Per test video (K sampled frames; each fake has the same frame indices):
  * v2 seal matrix per frame: authentic path, bit flips, every available
    deepfake of that frame under S1/S2/S3, lax-decoder outcome, revocation;
  * ablation of conventional constructions with the real deepfake as forgery;
  * the K frames as one chained stream; one frame flipped, replaced by its
    deepfake (S2) or dropped;
  * derivative registry: fingerprint distance deepfake-to-original, against the
    nearest frame of any *other* video.

Run (Colab or any machine holding the cache):
  DPF_NO_CALIBRATION_DELAY=1 python -m experiments.exp12_v2_realfakes \
      --cache <realfakes_cache> --results <out> --workers 2
Out: exp12_*.csv, exp12_run_info.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEED = 2026
META = {"title": "frame", "creator": "exp12"}
G: dict = {}


def _init():
    from experiments.qseal2_core import world
    G["W"] = world()


def _job(args):
    from experiments.qseal2_core import ablation, seal_matrix, stream_trial
    ds, path, flips = args
    rng = np.random.default_rng(int(hashlib.sha256(str(path).encode()).hexdigest()[:8], 16))
    z = np.load(path); vid = Path(path).stem
    real = z["real"]; K = len(real)
    fakes = {k[6:]: z[k] for k in z.files if k.startswith("fake__")}
    A, M, ABL, S = [], [], [], []
    for j in range(K):
        fr = np.ascontiguousarray(real[j])
        a, rows = seal_matrix(fr, {m: np.ascontiguousarray(F[j]) for m, F in fakes.items()},
                              G["W"], META, rng, flips)
        a.update({"dataset": ds, "video": vid, "frame": j}); A.append(a)
        for r in rows:
            r.update({"dataset": ds, "video": vid, "frame": j}); M.append(r)
    if fakes:
        m0 = sorted(fakes)[int(rng.integers(len(fakes)))]
        ABL = ablation(np.ascontiguousarray(real[0]), np.ascontiguousarray(fakes[m0][0]), G["W"], rng)
        if K >= 2:
            S = stream_trial([np.ascontiguousarray(f) for f in real],
                             [np.ascontiguousarray(f) for f in fakes[m0]], G["W"], rng)
            for r in S:
                r.update({"dataset": ds, "video": vid, "method": m0})
    return A, M, ABL, S


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=ROOT / "data" / "realfakes")
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--flips", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="max test videos per dataset")
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    from experiments.exp10_v2_photos import (ablation_table, derivative_sweep, stream_summary,
                                             summarise, write_csv)
    out = a.results; out.mkdir(parents=True, exist_ok=True); pre = f"{a.tag}exp12_"
    t0 = time.time()
    jobs = []
    for d in ("ffpp", "celebdf"):
        fs = sorted((a.cache / d / "test").glob("*.npz"))
        jobs += [(d, str(f), a.flips) for f in (fs[: a.limit] if a.limit else fs)]
    if not jobs:
        raise SystemExit(f"no test videos in {a.cache}; run exp9_extract_frames first")
    print(f"test videos: {len(jobs)}", flush=True)
    A, M, ABL, S = [], [], [], []
    with Pool(a.workers, initializer=_init) as pool:
        for n, (ar, mr, ab, sr) in enumerate(pool.imap_unordered(_job, jobs), 1):
            A += ar; M += mr; ABL += ab; S += sr
            if n % 10 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)} videos ({time.time() - t0:.0f}s)", flush=True)
    methods = sorted({r["forgery"] for r in M})
    summ, bym = summarise(A, M, methods)
    summ[0]["videos"] = len(jobs)
    # derivative false matches: nearest frame of a different video
    first = [r for r in A if r["frame"] == 0]
    sweep, nn = derivative_sweep(first, M, methods) if len(first) > 1 else ([], np.array([256]))
    from experiments.exp10_v2_photos import near_pairs
    write_csv(out / f"{pre}derivative_near_pairs.csv", near_pairs(first) if len(first) > 1 else [])
    for r in A:
        r.pop("phash")
    write_csv(out / f"{pre}v2_per_frame.csv", A); write_csv(out / f"{pre}v2_forgeries.csv", M)
    write_csv(out / f"{pre}v2_summary.csv", summ); write_csv(out / f"{pre}v2_by_method.csv", bym)
    write_csv(out / f"{pre}ablation.csv", ablation_table(ABL) if ABL else [])
    write_csv(out / f"{pre}derivative_sweep.csv", sweep)
    write_csv(out / f"{pre}stream_summary.csv", stream_summary(S) if S else [])
    (out / f"{pre}run_info.json").write_text(json.dumps(
        {"test_videos": len(jobs), "frames": len(A), "deepfake_frames": len(M), "workers": a.workers,
         "seconds": round(time.time() - t0), "nearest_other_video_min": int(nn.min()),
         "cache": str(a.cache), "seed": SEED}, indent=2))
    for r in summ + bym:
        print({k: (float(v) if isinstance(v, np.floating) else v) for k, v in r.items()})
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
