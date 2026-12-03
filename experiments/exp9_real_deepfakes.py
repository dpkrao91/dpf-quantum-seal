"""Experiment 9, stage 2: Quantum Seal and DPF against real deepfakes
(FaceForensics++ and Celeb-DF v2), using the cache from exp9_extract_frames.

What is measured (test splits only, unless stated)
  A  Authentic frames: DPF publish -> seal -> lossless transport -> open.
     False rejections of the seal; of DPF provenance as published (Algorithm 1);
     and of the hash-first DPF check recommended in Exp. 8.
  B  Deepfake substitution: the attacker replaces a sealed original frame with
     the *real* deepfake of the same frame (Deepfakes, Face2Face, FaceSwap,
     NeuralTextures, FaceShifter, Celeb-DF), under S1 in-place ciphertext edit,
     S2 full re-encryption with the recovered key, S3 re-seal with own key.
     False acceptances of the seal and of DPF provenance.
  C  Video segments: the K sampled frames of one video sealed as one container;
     one frame replaced by its deepfake (S1, S2).
  D  Random single-bit flips (--flips per frame).
  E  Detection on 224x224 face crops cut by stage 1 from the full-resolution
     frames (Haar box of the original frame, reused for its deepfake):
       E1 the DPF detector trained on synthetic data (as in the paper);
       E2 the same 14-feature gradient-boosted detector retrained on the
          FF++ train split (all methods), tested in-dataset (FF++ test, per
          method) and cross-dataset (Celeb-DF test).
     AUC with 95 % bootstrap intervals over videos.

Outputs (--results, default results/): exp9_*.csv, exp9_run_info.json; and
figures in paper/figures/ (fig17, fig18) unless --no-figures.

Run:   DPF_NO_CALIBRATION_DELAY=1 python -m experiments.exp9_real_deepfakes \
           --cache data/realfakes --workers 2
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

os.environ.setdefault("DPF_NO_CALIBRATION_DELAY", "1")

ROOT = Path(__file__).resolve().parents[1]
META = {"title": "frame", "creator": "benchmark"}
SEED = 2026
G: dict = {}


def upper95(n):
    return round(100 * (1 - 0.05 ** (1 / n)), 3) if n else ""


def wilson(k, n, z=1.96):
    if n == 0:
        return ("", "")
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; e = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(100 * max(0, c - e), 1), round(100 * min(1, c + e), 1))


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    allv = np.concatenate([pos, neg])
    for v in np.unique(allv):                      # average ranks for ties
        m = allv == v
        ranks[m] = ranks[m].mean()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def auc_ci(rows, method, key, n_boot=1000):
    """AUC of `key` for fakes of `method` vs reals, bootstrap over videos."""
    vids = sorted({r["video"] for r in rows})
    if not vids:
        return (float("nan"),) * 3
    by = {v: [r for r in rows if r["video"] == v] for v in vids}

    def one(vs):
        pos = [r[key] for v in vs for r in by[v] if r["label"] == method]
        neg = [r[key] for v in vs for r in by[v] if r["label"] == "real"]
        return auc(pos, neg)
    point = one(vids)
    rng = np.random.default_rng(SEED)
    bs = [one(list(rng.choice(vids, len(vids)))) for _ in range(n_boot)]
    bs = [b for b in bs if not np.isnan(b)]
    return (round(point, 3), round(float(np.percentile(bs, 2.5)), 3) if bs else "",
            round(float(np.percentile(bs, 97.5)), 3) if bs else "")


# --------------------------------------------------------------- workers
def _init(dev_sk: bytes, att_sk: bytes):
    from cryptography.hazmat.primitives import serialization as ser
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from src.pipeline import Pipeline
    from src.quantum_seal import TrustStore, TrustedDevice

    def dev(sk, label):
        pk = Ed25519PrivateKey.from_private_bytes(sk).public_key().public_bytes(
            ser.Encoding.Raw, ser.PublicFormat.Raw)
        return TrustedDevice("ed25519", pk, sk, label)
    G["pipe"] = Pipeline(algorithm="Falcon-512")
    G["dev"], G["att"] = dev(dev_sk, "camera"), dev(att_sk, "attacker")
    G["trust"] = TrustStore(); G["trust"].enroll(G["dev"])


def _crop_rows(z, ds, split, vid):
    """Detector features from the stage-1 face crops."""
    from src.detection.detector import extract_features
    ff = z["face_found"]
    out = []
    for key in z.files:
        if not key.startswith("crop_"):
            continue
        label = "real" if key == "crop_real" else key[6:]
        for j, c in enumerate(z[key]):
            out.append({"dataset": ds, "split": split, "video": vid, "frame": j, "label": label,
                        "face_found": int(ff[j]), "f": extract_features(c).tolist()})
    return out


def _features_only(args):
    """Train-split worker: face-crop features only."""
    ds, split, path = args
    return _crop_rows(np.load(path), ds, split, Path(path).stem)


def _test_job(args):
    ds, path, flips = args
    import hashlib
    import json as _json

    from src.crypto.dsa_wrapper import verify as dverify
    from src.pipeline import _sha3
    from src.quantum_seal import naive_decode, open_seal, seal
    from experiments.exp7_kodak_benchmark import attack_s1, attack_s2

    rng = np.random.default_rng(int(hashlib.sha256(str(path).encode()).hexdigest()[:8], 16))
    pipe, dev, att, trust = G["pipe"], G["dev"], G["att"], G["trust"]
    mb = _json.dumps(META, sort_keys=True).encode()
    z = np.load(path); vid = Path(path).stem
    real = z["real"]; K = len(real)
    fakes = {k[6:]: z[k] for k in z.files if k.startswith("fake__")}
    auth, subs, feats, segs = [], [], [], _crop_rows(z, ds, "test", vid)
    feats, segs = segs, []

    published = []
    for j in range(K):
        t0 = time.perf_counter(); P = pipe.publish(real[j], META); W = P.watermarked
        t_pub = time.perf_counter() - t0
        published.append(W)
        t0 = time.perf_counter(); blob = seal(W, dev, META); t_seal = time.perf_counter() - t0
        t0 = time.perf_counter()
        op = open_seal(bytes(bytearray(blob)), trust); t_open = time.perf_counter() - t0
        v = pipe.verify(W, META)
        rec = pipe.registry.lookup_asset(_sha3(W.tobytes() + mb))
        hash_first = rec is not None and dverify(pipe.pk, rec.media_hash, rec.signature, pipe.algorithm)
        destroyed = 0
        for _ in range(flips):
            x = bytearray(blob); x[int(rng.integers(len(x)))] ^= 1 << int(rng.integers(8))
            destroyed += int(not open_seal(bytes(x), trust).intact)
        auth.append({"dataset": ds, "video": vid, "frame": j, "h": W.shape[0], "w": W.shape[1],
                     "seal_ok": int(op.intact and np.array_equal(op.image, W)),
                     "dpf_alg1_ok": int(v.provenance_confirmed), "dpf_hashfirst_ok": int(hash_first),
                     "bitflips": flips, "bitflips_destroyed": destroyed,
                     "publish_ms": round(1e3 * t_pub, 1), "seal_ms": round(1e3 * t_seal, 1),
                     "open_ms": round(1e3 * t_open, 1), "overhead_bytes": len(blob) - W.nbytes})
        for m, F in fakes.items():
            Fj = F[j]
            v2 = pipe.verify(Fj, META)
            rec2 = pipe.registry.lookup_asset(_sha3(Fj.tobytes() + mb))
            hf2 = rec2 is not None and dverify(pipe.pk, rec2.media_hash, rec2.signature, pipe.algorithm)
            r1 = open_seal(attack_s1(blob, W, Fj), trust)
            b2 = attack_s2(blob, Fj); r2 = open_seal(b2, trust)
            r3 = open_seal(seal(Fj, att, META), trust)
            n2 = naive_decode(b2)
            diff = np.any(Fj != real[j], axis=2)
            subs.append({"dataset": ds, "video": vid, "frame": j, "method": m,
                         "changed_px_pct": round(100 * float(diff.mean()), 2),
                         "s1_destroyed": int(not r1.intact), "s2_destroyed": int(not r2.intact),
                         "s3_destroyed": int(not r3.intact),
                         "s2_sig_failed": int(not r2.checks.get("signature", False)),
                         "s2_circuit_failed": int(not r2.checks.get("quantum_circuit", False)),
                         "s2_naive_shows_fake": int(np.array_equal(n2, Fj)),
                         "dpf_alg1_accepts": int(v2.provenance_confirmed),
                         "dpf_hashfirst_accepts": int(hf2)})

    # C: segment seal of all K published frames; replace one frame by its deepfake
    if K >= 2:
        S = np.stack(published)
        sblob = seal(S, dev, META)
        seg_ok = open_seal(sblob, trust).intact
        for m, F in fakes.items():
            j = int(rng.integers(K))
            Sf = S.copy(); Sf[j] = F[j]
            segs.append({"dataset": ds, "video": vid, "method": m, "frames": K, "replaced": j,
                         "segment_authentic_ok": int(seg_ok),
                         "s1_destroyed": int(not open_seal(attack_s1(sblob, S, Sf), trust).intact),
                         "s2_destroyed": int(not open_seal(attack_s2(sblob, Sf), trust).intact)})
    return auth, subs, feats, segs


# ------------------------------------------------------------------- main
def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def cache_files(cache: Path, ds: str, split: str):
    return sorted((cache / ds / split).glob("*.npz"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=ROOT / "data" / "realfakes")
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--flips", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="max test videos per dataset")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--fig-dir", type=Path, default=ROOT / "paper" / "figures")
    ap.add_argument("--tag", default="", help="prefix for output files, e.g. mock_")
    a = ap.parse_args(argv)
    out = a.results; out.mkdir(parents=True, exist_ok=True)
    pre = f"{a.tag}exp9_"
    t_start = time.time()

    from cryptography.hazmat.primitives import serialization as ser
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    def sk():
        return Ed25519PrivateKey.generate().private_bytes(ser.Encoding.Raw, ser.PrivateFormat.Raw,
                                                          ser.NoEncryption())
    datasets = [d for d in ("ffpp", "celebdf") if cache_files(a.cache, d, "test")]
    if not datasets:
        raise SystemExit(f"no test videos in {a.cache}; run exp9_extract_frames first")
    jobs = []
    for d in datasets:
        fs = cache_files(a.cache, d, "test")
        jobs += [(d, str(f), a.flips) for f in (fs[: a.limit] if a.limit else fs)]
    print(f"test videos: {len(jobs)} ({', '.join(datasets)})", flush=True)

    A, S, F, SEG = [], [], [], []
    with Pool(a.workers, initializer=_init, initargs=(sk(), sk())) as pool:
        for n, (ar, sr, fr, gr) in enumerate(pool.imap_unordered(_test_job, jobs), 1):
            A += ar; S += sr; F += fr; SEG += gr
            if n % 10 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)} videos ({time.time() - t_start:.0f}s)", flush=True)

    # E2: retrain the DPF detector on FF++ train (if extracted)
    train_files = cache_files(a.cache, "ffpp", "train")
    TR = []
    if train_files:
        print(f"FF++ train videos for detector: {len(train_files)}", flush=True)
        with Pool(a.workers) as pool:
            for rows in pool.imap_unordered(_features_only, [("ffpp", "train", str(f)) for f in train_files]):
                TR += rows

    from experiments.exp7_kodak_benchmark import train_detector
    from src.detection.detector import FakeDetector
    synth = train_detector()
    X = np.array([r["f"] for r in F])
    sc_syn = synth.predict_proba(X)
    sc_ff = None
    if TR:
        Xtr = np.array([r["f"] for r in TR]); ytr = np.array([0 if r["label"] == "real" else 1 for r in TR])
        w = np.where(ytr == 0, (ytr == 1).sum() / max(1, (ytr == 0).sum()), 1.0)   # balance classes
        ffdet = FakeDetector()
        ffdet.clf.fit(Xtr, ytr, sample_weight=w)
        sc_ff = ffdet.predict_proba(X)
    for i, r in enumerate(F):
        r["score_synthetic"] = round(float(sc_syn[i]), 5)
        r["score_ffpp_trained"] = round(float(sc_ff[i]), 5) if sc_ff is not None else ""
        del r["f"]

    # ---------------------------------------------------------- summaries
    summ = []
    for d in datasets + ["ALL"]:
        aa = [r for r in A if d in ("ALL", r["dataset"])]
        ss = [r for r in S if d in ("ALL", r["dataset"])]
        if not aa:
            continue
        fr_seal = sum(1 - r["seal_ok"] for r in aa)
        fa_seal = sum(1 - r["s1_destroyed"] * r["s2_destroyed"] * r["s3_destroyed"] for r in ss)
        flips = sum(r["bitflips"] for r in aa); miss = flips - sum(r["bitflips_destroyed"] for r in aa)
        fr_dpf = sum(1 - r["dpf_alg1_ok"] for r in aa); fr_hf = sum(1 - r["dpf_hashfirst_ok"] for r in aa)
        summ.append({"dataset": d, "videos": len({(r["dataset"], r["video"]) for r in aa}),
                     "authentic_frames": len(aa), "deepfake_frames": len(ss),
                     "seal_false_reject": fr_seal, "seal_fr_ub95_pct": upper95(len(aa)) if fr_seal == 0 else "",
                     "seal_false_accept": fa_seal, "seal_fa_ub95_pct": upper95(len(ss)) if fa_seal == 0 else "",
                     "bitflips": flips, "bitflips_missed": miss,
                     "dpf_alg1_false_reject": fr_dpf,
                     "dpf_alg1_fr_pct": round(100 * fr_dpf / len(aa), 1),
                     "dpf_alg1_fr_ci": "%s-%s" % wilson(fr_dpf, len(aa)),
                     "dpf_hashfirst_false_reject": fr_hf,
                     "dpf_false_accept": sum(r["dpf_alg1_accepts"] for r in ss),
                     "dpf_hashfirst_false_accept": sum(r["dpf_hashfirst_accepts"] for r in ss),
                     "s2_sig_failed_pct": round(100 * np.mean([r["s2_sig_failed"] for r in ss]), 1) if ss else "",
                     "s2_circuit_failed_pct": round(100 * np.mean([r["s2_circuit_failed"] for r in ss]), 1) if ss else "",
                     "median_seal_ms": float(np.median([r["seal_ms"] for r in aa])),
                     "median_open_ms": float(np.median([r["open_ms"] for r in aa]))})
    per_method = []
    for d in datasets:
        Fd = [r for r in F if r["dataset"] == d]
        for m in sorted({r["method"] for r in S if r["dataset"] == d}):
            ss = [r for r in S if r["dataset"] == d and r["method"] == m]
            caught = sum(r["s1_destroyed"] * r["s2_destroyed"] * r["s3_destroyed"] for r in ss)
            a_syn = auc_ci(Fd, m, "score_synthetic")
            a_ff = auc_ci(Fd, m, "score_ffpp_trained") if sc_ff is not None else ("", "", "")
            fk = [r for r in Fd if r["label"] == m]
            per_method.append({
                "dataset": d, "method": m, "frames": len(ss),
                "mean_changed_px_pct": round(float(np.mean([r["changed_px_pct"] for r in ss])), 2),
                "seal_caught_pct": round(100 * caught / len(ss), 2),
                "seal_ci": "%s-%s" % wilson(caught, len(ss)),
                "dpf_provenance_caught_pct": round(100 * (1 - np.mean([r["dpf_alg1_accepts"] for r in ss])), 2),
                "segment_destroyed_pct": round(100 * np.mean([g["s1_destroyed"] * g["s2_destroyed"] for g in SEG
                                                             if g["dataset"] == d and g["method"] == m]), 2)
                if any(g["dataset"] == d and g["method"] == m for g in SEG) else "",
                "auc_synthetic_detector": a_syn[0], "auc_synthetic_ci": f"{a_syn[1]}-{a_syn[2]}",
                "auc_ffpp_trained_detector": a_ff[0], "auc_ffpp_trained_ci": f"{a_ff[1]}-{a_ff[2]}",
                "tpr_at_0.5_ffpp_trained": round(100 * np.mean([r["score_ffpp_trained"] > 0.5 for r in fk]), 1)
                if sc_ff is not None and fk else "",
            })
    reals = [r for r in F if r["label"] == "real"]
    det_fpr = []
    for d in datasets:
        rr = [r for r in reals if r["dataset"] == d]
        det_fpr.append({"dataset": d, "real_frames": len(rr),
                        "fpr_synthetic_pct": round(100 * np.mean([r["score_synthetic"] > 0.5 for r in rr]), 1),
                        "fpr_ffpp_trained_pct": round(100 * np.mean([r["score_ffpp_trained"] > 0.5 for r in rr]), 1)
                        if sc_ff is not None else "",
                        "face_found_pct": round(100 * np.mean([r["face_found"] for r in rr]), 1)})

    write_csv(out / f"{pre}authentic.csv", A)
    write_csv(out / f"{pre}substitutions.csv", S)
    write_csv(out / f"{pre}segments.csv", SEG)
    write_csv(out / f"{pre}detector_scores.csv", F)
    write_csv(out / f"{pre}summary.csv", summ)
    write_csv(out / f"{pre}per_method.csv", per_method)
    write_csv(out / f"{pre}detector_fpr.csv", det_fpr)
    (out / f"{pre}run_info.json").write_text(json.dumps({
        "datasets": datasets, "test_videos": len(jobs), "ffpp_train_videos": len(train_files),
        "frames_per_video": int(max(r["frame"] for r in A) + 1) if A else 0,
        "flips_per_frame": a.flips, "workers": a.workers, "seconds": round(time.time() - t_start),
        "cache": str(a.cache), "seed": SEED}, indent=2))
    for r in summ + per_method + det_fpr:
        print(r)
    if not a.no_figures:
        figures(per_method, F, sc_ff is not None, a.tag, a.fig_dir)
    print(f"done in {time.time() - t_start:.0f}s")


def figures(per_method, F, have_ff, tag="", fig_dir=None):
    import matplotlib
    matplotlib.use("Agg")
    from experiments.exp7_kodak_benchmark import AQUA, BLUE, GREY, INK2, ORANGE, _style
    plt = _style()
    fig_dir = Path(fig_dir or ROOT / "paper" / "figures"); fig_dir.mkdir(parents=True, exist_ok=True)
    lab = [f"{'FF++' if p['dataset'] == 'ffpp' else 'Celeb-DF'}\n{p['method']}" for p in per_method]
    x = np.arange(len(per_method))
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    series = [("auc_synthetic_detector", "Detector, synthetic-trained (AUC×100)", GREY),
              ("auc_ffpp_trained_detector", "Detector, FF++-trained (AUC×100)", ORANGE),
              ("dpf_provenance_caught_pct", "DPF provenance caught (%)", BLUE),
              ("seal_caught_pct", "Quantum seal destroyed (%)", AQUA)]
    series = [s for s in series if have_ff or s[0] != "auc_ffpp_trained_detector"]
    w = 0.8 / len(series)
    for k, (key, name, c) in enumerate(series):
        vals = [float(p[key]) * (100 if key.startswith("auc") else 1) if p[key] != "" else 0 for p in per_method]
        ax.bar(x + (k - (len(series) - 1) / 2) * w, vals, w * 0.9, color=c, label=name)
    ax.axhline(50, color=INK2, lw=0.8, ls="--")
    ax.set_xticks(x, lab, fontsize=7); ax.set_ylim(0, 105)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7)
    ax.grid(axis="x", visible=False)
    fig.savefig(fig_dir / f"{tag}fig17_real_deepfakes.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / f"{tag}fig17_real_deepfakes.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    if have_ff:
        fig, ax = plt.subplots(figsize=(3.8, 3.5))
        ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1)
        for d, c, name in (("ffpp", BLUE, "FF++ test (in-dataset)"), ("celebdf", ORANGE, "Celeb-DF (cross-dataset)")):
            pos = np.array([r["score_ffpp_trained"] for r in F if r["dataset"] == d and r["label"] != "real"])
            neg = np.array([r["score_ffpp_trained"] for r in F if r["dataset"] == d and r["label"] == "real"])
            if len(pos) and len(neg):
                th = np.unique(np.concatenate([pos, neg, [-1, 2]]))[::-1]
                ax.plot([(neg >= t).mean() for t in th], [(pos >= t).mean() for t in th], color=c, lw=2,
                        label=f"{name}, AUC {auc(pos, neg):.2f}")
        ax.plot([0, 0, 1], [0, 1, 1], color=AQUA, lw=2, label="Quantum seal")
        ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate")
        ax.legend(fontsize=7, loc="lower right")
        fig.savefig(fig_dir / f"{tag}fig18_cross_dataset_roc.pdf", bbox_inches="tight")
        fig.savefig(fig_dir / f"{tag}fig18_cross_dataset_roc.png", bbox_inches="tight", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()
