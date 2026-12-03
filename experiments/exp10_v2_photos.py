"""Experiment 10 (E-H): the v2 seal on the 723 benchmark photographs of Experiment C.

  E  Ablation. Five conventional constructions and the v1/v2 seals against five
     attacks: what a lax decoder (skips all checks) shows, and whether a strict
     verifier accepts. Evidence for the inventive step.
  F  Derivative registry. Perceptual-fingerprint distance of the 11 manipulations
     to their sealed original, against the nearest *other* photograph.
  G  v2 seal matrix. ML-DSA-65 device certificate, registry gate, counter:
     authentic path, bit flips, 11 manipulations x S1/S2/S3, revocation, cost.
  H  Stream chain. 90 pseudo-streams of 8 photographs; one segment flipped,
     replaced (S2) or dropped; with and without anchors every 4 segments.

Run:  python -m experiments.exp10_v2_photos --workers 2      (about 10 minutes)
Out:  results/exp10_*.csv, paper/figures/fig20_ablation.*, fig21_derivative.*
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEED = 2026
META = {"title": "benchmark", "creator": "exp10"}
MANIPS = ["face_swap", "copy_move", "inpaint_removal", "splice_hard", "blur_retouch",
          "colour_grade", "jpeg_q90", "resample_x0.5", "noise_s2", "crop_rescale", "one_pixel"]
G: dict = {}


def upper95(n):
    return round(100 * (1 - 0.05 ** (1 / n)), 3) if n else ""


def _init():
    from experiments.qseal2_core import world
    G["W"] = world()


def _job(args):
    import cv2

    from experiments.exp7_kodak_benchmark import manipulate
    from experiments.exp8_large_benchmark import load
    from experiments.qseal2_core import ablation, seal_matrix
    k, (ds, name, path), donor_path = args
    rng = np.random.default_rng(SEED + k)
    img, donor = load(path), load(donor_path)
    fakes = {}
    for m in MANIPS:
        f, _ = manipulate(m, img, donor, None, rng)
        fakes[m] = np.ascontiguousarray(f if f.shape == img.shape else
                                        cv2.resize(f, (img.shape[1], img.shape[0])))
    a, rows = seal_matrix(img, fakes, G["W"], META, rng)
    a.update({"dataset": ds, "image": name, "h": img.shape[0], "w": img.shape[1]})
    for r in rows:
        r.update({"dataset": ds, "image": name})
    return a, rows, ablation(img, fakes["face_swap"], G["W"], rng)


def summarise(A, M, labels):
    # ---- G summary
    nA, nM = len(A), len(M)
    flips = sum(r["bitflips"] for r in A)
    fa = sum(1 - r["s1_destroyed"] * r["s2_destroyed"] * r["s3_destroyed"] for r in M)
    summ = [{"photos": nA, "manipulated": nM,
             "seal_false_reject": sum(1 - r["seal_ok"] for r in A), "seal_fr_ub95_pct": upper95(nA),
             "seal_false_accept": fa, "seal_fa_ub95_pct": upper95(nM),
             "bitflips": flips, "bitflips_missed": flips - sum(r["bitflips_destroyed"] for r in A),
             "bitflip_lax_max_corr": max(r["bitflip_naive_max_corr"] for r in A),
             "s2_lax_shows_fake": sum(r["s2_lax_shows_fake"] for r in M),
             "s2_lax_ub95_pct": upper95(nM),
             "s1_lax_shows_fake": sum(r["s1_lax_shows_fake"] for r in M),
             "s2_gate_refused_pct": round(100 * np.mean([r["s2_gate_refused"] for r in M]), 2),
             "s2_sig_failed_pct": round(100 * np.mean([r["s2_sig_failed"] for r in M]), 2),
             "s2_circuit_failed_pct": round(100 * np.mean([r["s2_circuit_failed"] for r in M]), 2),
             "opened_without_gate": sum(r["no_gate_opened"] for r in A),
             "opened_after_revocation": sum(r["revoked_opened"] for r in A),
             "revoked_lax_max_corr": max(r["revoked_lax_corr"] for r in A),
             "median_seal_ms": float(np.median([r["seal_ms"] for r in A])),
             "median_open_ms": float(np.median([r["open_ms"] for r in A])),
             "median_overhead_bytes": int(np.median([r["overhead_bytes"] for r in A]))}]
    bym = []
    for m in labels:
        mm = [r for r in M if r["forgery"] == m]
        bym.append({"manipulation": m, "n": len(mm),
                    "seal_destroyed_pct": round(100 * np.mean([r["s1_destroyed"] * r["s2_destroyed"] * r["s3_destroyed"] for r in mm]), 2),
                    "s2_lax_shows_fake_pct": round(100 * np.mean([r["s2_lax_shows_fake"] for r in mm]), 2),
                    "median_phash_dist": float(np.median([r["phash_dist"] for r in mm])),
                    "p95_phash_dist": float(np.percentile([r["phash_dist"] for r in mm], 95))})

    return summ, bym


def ablation_table(ABL):
    from experiments.qseal2_core import ATTACKS, KINDS
    # ---- E ablation
    agg = defaultdict(list)
    for r in ABL:
        agg[(r["construction"], r["attack"])].append(r)
    abl = [{"construction": c, "attack": at, "n": len(agg[(c, at)]),
            "lax_usable_pct": round(100 * np.mean([r["lax_usable"] for r in agg[(c, at)]]), 1),
            "lax_shows_forgery_pct": round(100 * np.mean([r["lax_shows_forgery"] for r in agg[(c, at)]]), 1),
            "strict_accepts_pct": round(100 * np.mean([r["strict_accepts"] for r in agg[(c, at)]]), 1)}
           for c in KINDS for at in ATTACKS]

    return abl


def derivative_sweep(A, M, labels):
    nA = len(A)
    # ---- F derivative registry
    H = np.unpackbits(np.frombuffer(b"".join(bytes.fromhex(r["phash"]) for r in A), np.uint8)).reshape(nA, 256)
    D = (H[:, None, :] != H[None, :, :]).sum(axis=2); np.fill_diagonal(D, 999)
    nn = D.min(axis=1)                                   # nearest other photograph
    sweep = []
    for tau in (8, 16, 24, 32, 40, 48, 56, 64, 72, 80):
        row = {"threshold": tau, "false_match_pct": round(100 * float((nn <= tau).mean()), 2),
               "recall_all_pct": round(100 * np.mean([r["phash_dist"] <= tau for r in M]), 2)}
        for m in labels:
            row[f"recall_{m}"] = round(100 * np.mean([r["phash_dist"] <= tau for r in M if r["forgery"] == m]), 1)
        sweep.append(row)

    return sweep, nn


def near_pairs(A, limit=80):
    """Pairs of different items whose fingerprints are within ``limit`` bits
    (in the benchmarks these are the same picture present in two datasets)."""
    H = np.unpackbits(np.frombuffer(b"".join(bytes.fromhex(r["phash"]) for r in A), np.uint8)).reshape(len(A), 256)
    D = (H[:, None, :] != H[None, :, :]).sum(axis=2)
    key = "image" if "image" in A[0] else "video"
    return [{"a": f'{A[i]["dataset"]}/{A[i][key]}', "b": f'{A[j]["dataset"]}/{A[j][key]}', "distance": int(D[i, j])}
            for i in range(len(A)) for j in range(i + 1, len(A)) if D[i, j] <= limit]


def stream_summary(S):
    ssum = []
    for anchor in sorted({r['anchor_every'] for r in S}):
        for at in ("bit flip", "S2 replace frame", "drop segment"):
            ss = [r for r in S if r["anchor_every"] == anchor and r["attack"] == at]
            if not ss:
                continue
            later = sum(r["later_in_group"] for r in ss)
            ssum.append({"anchor_every": anchor, "attack": at, "streams": len(ss),
                         "authentic_streams_ok": sum(r["authentic_all_ok"] for r in ss),
                         "earlier_segments_intact_pct": round(100 * np.mean([r["before_intact"] for r in ss]), 1),
                         "tampered_destroyed_pct": round(100 * np.mean([r["tampered_destroyed"] for r in ss]), 1),
                         "later_segments": later,
                         "later_destroyed": sum(r["later_destroyed"] for r in ss),
                         "later_lax_max_corr": max(r["later_lax_max_corr"] for r in ss),
                         "next_group_intact_pct": round(100 * np.mean([r["next_group_intact"] for r in ss]), 1),
                         "trailer_flagged_pct": round(100 * np.mean([1 - r["trailer_complete"] for r in ss]), 1)})

    return ssum


def write_csv(path, rows):
    if rows:
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args(argv)
    from experiments.exp8_large_benchmark import catalogue, load
    from experiments.qseal2_core import ATTACKS, KINDS, stream_trial, world
    items = catalogue()
    if a.limit:
        items = items[: a.limit]
    out = a.results; out.mkdir(parents=True, exist_ok=True); pre = f"{a.tag}exp10_"
    t0 = time.time()
    jobs = [(k, it, items[(k + 1) % len(items)][2]) for k, it in enumerate(items)]
    A, M, ABL = [], [], []
    with Pool(a.workers, initializer=_init) as pool:
        for n, (ar, rows, ab) in enumerate(pool.imap(_job, jobs), 1):
            A.append(ar); M += rows; ABL += ab
            if n % 50 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)} photos ({time.time() - t0:.0f}s)", flush=True)

    summ, bym = summarise(A, M, MANIPS)
    abl = ablation_table(ABL)
    sweep, nn = derivative_sweep(A, M, MANIPS)
    nA = len(A)

    # ---- H streams
    W = world(); rng = np.random.default_rng(SEED)
    S = []
    L = 8
    for s in range(len(items) // L):
        chunk = items[s * L:(s + 1) * L]
        frames = [load(p) for _, _, p in chunk]
        import cv2
        fakes = [np.ascontiguousarray(cv2.resize(frames[(j + 1) % L], (f.shape[1], f.shape[0])))
                 for j, f in enumerate(frames)]
        for anchor in (0, 4):
            for r in stream_trial(frames, fakes, W, rng, anchor):
                r["stream"] = s; S.append(r)
    ssum = stream_summary(S)

    write_csv(out / f"{pre}derivative_near_pairs.csv", near_pairs(A))
    for r in A:
        r.pop("phash")
    write_csv(out / f"{pre}v2_per_image.csv", A); write_csv(out / f"{pre}v2_forgeries.csv", M)
    write_csv(out / f"{pre}v2_summary.csv", summ); write_csv(out / f"{pre}v2_by_manipulation.csv", bym)
    write_csv(out / f"{pre}ablation.csv", abl); write_csv(out / f"{pre}derivative_sweep.csv", sweep)
    write_csv(out / f"{pre}stream_summary.csv", ssum)
    (out / f"{pre}run_info.json").write_text(json.dumps(
        {"photos": nA, "workers": a.workers, "seconds": round(time.time() - t0), "seed": SEED,
         "nearest_other_photo_min": int(nn.min()), "nearest_other_photo_p1": float(np.percentile(nn, 1))}, indent=2))
    for r in summ + ssum:
        print(r)
    if not a.no_figures:
        figures(abl, M, nn, a.tag)
    print(f"done in {time.time() - t0:.0f}s")


def figures(abl, M, nn, tag=""):
    from experiments.exp7_kodak_benchmark import AQUA, GREY, INK, ORANGE, _style
    from experiments.qseal2_core import ATTACKS, KINDS
    plt = _style()
    fig_dir = ROOT / "paper" / "figures"
    val = {(r["construction"], r["attack"]): r for r in abl}
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    Z = np.array([[val[(c, at)]["lax_usable_pct"] for at in ATTACKS] for c in KINDS])
    ax.imshow(Z, cmap="OrRd", vmin=0, vmax=140, aspect="auto")
    for i, c in enumerate(KINDS):
        for j, at in enumerate(ATTACKS):
            v = val[(c, at)]
            txt = "destroyed" if v["lax_usable_pct"] < 0.5 else (
                "shows forgery" if v["lax_shows_forgery_pct"] > 50 else "image usable")
            ax.text(j, i, txt, ha="center", va="center", fontsize=7,
                    color=INK if v["lax_usable_pct"] > 0.5 else "#0b6b48",
                    fontweight="bold" if v["lax_usable_pct"] < 0.5 else "normal")
    ax.set_xticks(range(len(ATTACKS)), ATTACKS, fontsize=7); ax.set_yticks(range(len(KINDS)), KINDS, fontsize=7)
    ax.grid(False); ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(fig_dir / f"{tag}fig20_ablation.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / f"{tag}fig20_ablation.png", bbox_inches="tight", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    bins = np.arange(0, 140, 4)
    ax.hist([r["phash_dist"] for r in M if r["forgery"] != "crop_rescale"], bins=bins, color=AQUA,
            alpha=0.85, label="manipulated copy vs its sealed original", density=True)
    ax.hist([r["phash_dist"] for r in M if r["forgery"] == "crop_rescale"], bins=bins, color=GREY,
            alpha=0.85, label="5 % crop + rescale vs original", density=True)
    ax.hist(nn, bins=bins, color=ORANGE, alpha=0.85, label="nearest other photograph", density=True)
    ax.set_xlabel("Hamming distance of 256-bit perceptual fingerprints"); ax.set_ylabel("density")
    ax.legend(fontsize=7)
    fig.savefig(fig_dir / f"{tag}fig21_derivative.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / f"{tag}fig21_derivative.png", bbox_inches="tight", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
