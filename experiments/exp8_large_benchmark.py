"""Experiment 8: large-scale, multi-source benchmark (723 photos, 6 datasets).

Purpose: test whether the 100 % results of Experiments 6-7 are an artefact of
a small or easy test set (over-fitting in the broad sense), and measure the
false-rejection rate on untouched photos, at scale.

Datasets (put under data/; none are redistributed, see data/bench/README.md)
    kodak      24   Kodak Lossless True Color Image Suite        data/kodak/
    bsds500   500   Berkeley Segmentation Dataset 500 (train+val+test)
    urban100  100   Urban100 HR (Huang et al. 2015)
    sunhays80  80   Sun-Hays80 HR (Sun & Hays 2012)
    set14      14   Set14 HR (Zeyde et al. 2010)
    set5        5   Set5 HR (Bevilacqua et al. 2012)
    Images are converted to RGB, cropped by at most one row/column to even
    dimensions (the DPF wavelet watermark requires even sizes), and those
    with a long side above 1024 px are left as they are (none exceed 1024).

Per photo
    A  authentic path: DPF publish -> seal -> lossless transport (file write/
       read, base64 round trip) -> open. Measures FALSE REJECTIONS of the seal
       and of DPF provenance; plus restricted-mode outsider attempt.
    B  11 manipulations x 3 attacker strategies (as in Exp. 7), plus DPF
       provenance and the DPF detector on each manipulated image.
    C  20 random single-bit flips anywhere in the sealed file.
    D  quantum attestation, L = 1, 2, 4 layers, FakeBrisbane noise model.

Statistics: Wilson 95 % intervals; for zero-failure outcomes the exact
one-sided 95 % upper bound 1 - 0.05**(1/n) (about 3/n, "rule of three").

Run:  DPF_NO_CALIBRATION_DELAY=1 python -m experiments.exp8_large_benchmark [--workers 2]
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

os.environ.setdefault("DPF_NO_CALIBRATION_DELAY", "1")

from PIL import Image  # noqa: E402

from experiments.exp7_kodak_benchmark import (MANIPS, attack_s1, attack_s2,  # noqa: E402
                                              face_box, manipulate, ssim, tvd,
                                              train_detector, wilson)

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "paper" / "figures"
META = {"title": "bench", "creator": "benchmark"}
SEED = 2026
N_FLIPS = 20
DATASETS = [("kodak", ROOT / "data" / "kodak", "kodim*.png"),
            ("bsds500", ROOT / "data" / "bench" / "bsds500", "*.jpg"),
            ("urban100", ROOT / "data" / "bench" / "urban100", "*.png"),
            ("sunhays80", ROOT / "data" / "bench" / "sunhays80", "*.png"),
            ("set14", ROOT / "data" / "bench" / "set14", "*.png"),
            ("set5", ROOT / "data" / "bench" / "set5", "*.png")]


def load(path):
    im = np.asarray(Image.open(path).convert("RGB"))
    h, w = im.shape[:2]
    return np.ascontiguousarray(im[: h - h % 2, : w - w % 2])


def catalogue():
    items = []
    for ds, folder, pat in DATASETS:
        files = sorted(folder.glob(pat))
        if not files:
            raise SystemExit(f"no images for {ds} in {folder}")
        items += [(ds, f.stem, str(f)) for f in files]
    return items


def upper95(n):
    return round(100 * (1 - 0.05 ** (1 / n)), 3) if n else 100.0


# --------------------------------------------------------------- workers
G = {}


def _face_job(item):
    ds, name, path = item
    im = load(path)
    fb = face_box(im)
    if fb is None:
        return name, None
    x, y, w, h = fb
    return name, im[y:y + h, x:x + w].copy()


def _init(det, dev_sk, att_sk, rpk, rsk, osk, faces):
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime.fake_provider import FakeBrisbane

    from src.pipeline import Pipeline
    from src.quantum_seal import TrustStore, TrustedDevice
    from src.quantum_seal.device import _keygen  # noqa: F401
    from cryptography.hazmat.primitives import serialization as ser
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    def dev_from(sk, label):
        pk = Ed25519PrivateKey.from_private_bytes(sk).public_key().public_bytes(
            ser.Encoding.Raw, ser.PublicFormat.Raw)
        return TrustedDevice("ed25519", pk, sk, label)

    G["pub"] = Pipeline(algorithm="Falcon-512")                 # no veto at publish
    G["ver"] = Pipeline(algorithm="Falcon-512", detector=det,
                        registry=G["pub"].registry)
    G["ver"].pk, G["ver"].sk = G["pub"].pk, G["pub"].sk
    G["dev"] = dev_from(dev_sk, "camera")
    G["att"] = dev_from(att_sk, "attacker")
    G["trust"] = TrustStore(); G["trust"].enroll(G["dev"])
    G["rpk"], G["rsk"], G["osk"] = rpk, rsk, osk
    G["faces"] = faces
    G["face_names"] = sorted(faces)
    G["backend"] = FakeBrisbane()
    G["noisy"] = AerSimulator.from_backend(G["backend"])


def _job(args):
    k, (ds, name, path), donor_path = args
    from qiskit import transpile

    from src.quantum_seal import naive_decode, open_seal, parse, seal
    from src.quantum_seal.circuit import SealCircuit
    from src.quantum_seal.container import _sha3

    rng = np.random.default_rng(SEED + k)
    img = load(path)
    pub, ver, dev, trust = G["pub"], G["ver"], G["dev"], G["trust"]

    # ---------------------------------------------- A: authentic path
    t0 = time.perf_counter(); P = pub.publish(img, META); t_pub = time.perf_counter() - t0
    W = P.watermarked
    t0 = time.perf_counter(); blob = seal(W, dev, META); t_seal = time.perf_counter() - t0
    transported = base64.b64decode(base64.b64encode(bytes(bytearray(blob))))
    t0 = time.perf_counter(); op = open_seal(transported, trust); t_open = time.perf_counter() - t0
    seal_ok = op.intact and np.array_equal(op.image, W)
    v_auth = ver.verify(W, META)
    rblob = seal(W, dev, META, recipients={"newsroom": G["rpk"]})
    a_row = {"dataset": ds, "image": name, "h": W.shape[0], "w": W.shape[1],
             "face": int(name in G["faces"]),
             "seal_authentic_ok": int(seal_ok),
             "dpf_provenance_authentic_ok": int(v_auth.provenance_confirmed),
             "restricted_owner_ok": int(open_seal(rblob, trust, recipient_sk=G["rsk"]).intact),
             "restricted_outsider_opened": int(open_seal(rblob, trust, recipient_sk=G["osk"]).intact),
             "detector_score_authentic": round(float(ver.detector.predict_proba(
                 __import__("src.detection.detector", fromlist=["x"]).extract_features(W)
                 .reshape(1, -1))[0]), 4),
             "publish_ms": round(1e3 * t_pub, 1), "seal_ms": round(1e3 * t_seal, 1),
             "open_ms": round(1e3 * t_open, 1), "overhead_bytes": len(blob) - W.nbytes}

    # ---------------------------------------------- B: manipulations
    donor = load(donor_path)
    donor_face = None
    if name in G["faces"]:
        others = [n for n in G["face_names"] if n != name]
        donor_face = G["faces"][others[k % len(others)]] if others else None
    m_rows = []
    for m in MANIPS:
        if m == "face_swap" and donor_face is not None:
            fb = face_box(W)
            fh, fw = donor_face.shape[:2]
            fake, kind = manipulate(m, W, donor_face, (0, 0, fw, fh), rng) if fb else \
                manipulate(m, W, donor, None, rng)
        else:
            fake, kind = manipulate(m, W, donor, None, rng)
        if np.array_equal(fake, W):          # e.g. a no-op on a flat region
            fake = W.copy(); fake[0, 0, 0] ^= 1
        v = ver.verify(fake, META)
        b1, b2, b3 = attack_s1(blob, W, fake), attack_s2(blob, fake), seal(fake, G["att"], META)
        r1, r2, r3 = open_seal(b1, trust), open_seal(b2, trust), open_seal(b3, trust)
        m_rows.append({
            "dataset": ds, "image": name, "manipulation": m, "kind": kind,
            "ssim_vs_published": round(ssim(W, fake), 4),
            "dpf_provenance_detected": int(not v.provenance_confirmed),
            "detector_score": round(float(v.detector_score), 4) if v.detector_score is not None else "",
            "s1_destroyed": int(not r1.intact), "s2_destroyed": int(not r2.intact),
            "s3_destroyed": int(not r3.intact),
            "s1_naive_abs_corr": round(abs(float(np.corrcoef(
                naive_decode(b1).ravel().astype(float), fake.ravel().astype(float))[0, 1])), 4),
            "s2_sig_failed": int(not r2.checks.get("signature", False)),
            "s2_circuit_failed": int(not r2.checks.get("quantum_circuit", False)),
        })

    # ---------------------------------------------- C: random bit flips
    destroyed, naive_corr = 0, []
    for _ in range(N_FLIPS):
        x = bytearray(blob); pos = int(rng.integers(len(x))); x[pos] ^= 1 << int(rng.integers(8))
        destroyed += int(not open_seal(bytes(x), trust).intact)
        try:
            nd = naive_decode(bytes(x))
            naive_corr.append(abs(float(np.corrcoef(nd.ravel().astype(float),
                                                    W.ravel().astype(float))[0, 1])))
        except Exception:  # noqa: BLE001
            naive_corr.append(0.0)
    a_row["bitflip_trials"] = N_FLIPS
    a_row["bitflip_destroyed"] = destroyed
    a_row["bitflip_naive_max_abs_corr"] = round(max(naive_corr), 4)

    # ---------------------------------------------- D: attestation
    att_rows = []
    nonce = bytes.fromhex(parse(blob).header["nonce"])
    d = _sha3(b"qseal-pixels", str(W.shape).encode(), W.tobytes())
    W2 = W.copy(); W2[0, 0, 0] ^= 1
    d2 = _sha3(b"qseal-pixels", str(W2.shape).encode(), W2.tobytes())
    for L in (1, 2, 4):
        g = SealCircuit.from_seed(SealCircuit.seed_for(nonce, d, dev.device_id), 8, L)
        im = SealCircuit.from_seed(SealCircuit.seed_for(nonce, d2, dev.device_id), 8, L)
        tq = transpile(g.to_qiskit(), G["backend"], optimization_level=1,
                       initial_layout=list(range(8)), seed_transpiler=1)
        cn = G["noisy"].run(tq, shots=4000, seed_simulator=SEED + k).result().get_counts()
        att_rows.append({"dataset": ds, "image": name, "layers": L,
                         "tvd_genuine": round(tvd(cn, g.probabilities(), 8), 4),
                         "tvd_impostor": round(tvd(cn, im.probabilities(), 8), 4)})
    return a_row, m_rows, att_rows


# ------------------------------------------------------------------ main
def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def summarise(A, M, T):
    S = []

    def block(label, aa, mm):
        n_a, n_m = len(aa), len(mm)
        fr_seal = n_a - sum(r["seal_authentic_ok"] for r in aa)
        fr_dpf = n_a - sum(r["dpf_provenance_authentic_ok"] for r in aa)
        fa = sum(1 - r["s1_destroyed"] * r["s2_destroyed"] * r["s3_destroyed"] for r in mm)
        fa_dpf = sum(1 - r["dpf_provenance_detected"] for r in mm)
        det_tp = sum(float(r["detector_score"]) > 0.5 for r in mm)
        det_fp = sum(r["detector_score_authentic"] > 0.5 for r in aa)
        flips = sum(r["bitflip_trials"] for r in aa)
        flip_miss = flips - sum(r["bitflip_destroyed"] for r in aa)
        return {
            "subset": label, "photos": n_a, "manipulated": n_m,
            "seal_false_reject": fr_seal, "seal_false_reject_ub95_pct": upper95(n_a) if fr_seal == 0 else "",
            "seal_false_accept": fa, "seal_false_accept_ub95_pct": upper95(n_m) if fa == 0 else "",
            "seal_caught_pct": round(100 * (n_m - fa) / n_m, 2),
            "dpf_false_reject": fr_dpf, "dpf_false_accept": fa_dpf,
            "dpf_caught_pct": round(100 * (n_m - fa_dpf) / n_m, 2),
            "bitflip_trials": flips, "bitflip_missed": flip_miss,
            "bitflip_missed_ub95_pct": upper95(flips) if flip_miss == 0 else "",
            "detector_tpr_pct": round(100 * det_tp / n_m, 1),
            "detector_tpr_ci": "%s-%s" % wilson(det_tp, n_m),
            "detector_fpr_pct": round(100 * det_fp / n_a, 1),
            "detector_fpr_ci": "%s-%s" % wilson(det_fp, n_a),
            "detector_auc": round(auc([float(r["detector_score"]) for r in mm],
                                      [r["detector_score_authentic"] for r in aa]), 3),
            "restricted_outsider_opened": sum(r["restricted_outsider_opened"] for r in aa),
        }

    S.append(block("ALL", A, M))
    for ds, _, _ in DATASETS:
        aa = [r for r in A if r["dataset"] == ds]
        if aa:
            S.append(block(ds, aa, [r for r in M if r["dataset"] == ds]))
    PM = []
    for m in MANIPS:
        mm = [r for r in M if r["manipulation"] == m]
        n = len(mm)
        caught = sum(r["s1_destroyed"] * r["s2_destroyed"] * r["s3_destroyed"] for r in mm)
        PM.append({"manipulation": m, "n": n,
                   "faces_swapped": sum(r["kind"] == "face" for r in mm) if m == "face_swap" else "",
                   "mean_ssim": round(float(np.mean([r["ssim_vs_published"] for r in mm])), 4),
                   "seal_caught_pct": round(100 * caught / n, 2),
                   "seal_ci": "%s-%s" % wilson(caught, n),
                   "dpf_caught_pct": round(100 * sum(r["dpf_provenance_detected"] for r in mm) / n, 2),
                   "detector_tpr_pct": round(100 * sum(float(r["detector_score"]) > 0.5 for r in mm) / n, 1),
                   "s2_sig_failed_pct": round(100 * sum(r["s2_sig_failed"] for r in mm) / n, 1),
                   "s2_circuit_failed_pct": round(100 * sum(r["s2_circuit_failed"] for r in mm) / n, 1)})
    AT = []
    for L in (1, 2, 4):
        tt = [r for r in T if r["layers"] == L]
        g = np.array([r["tvd_genuine"] for r in tt]); i = np.array([r["tvd_impostor"] for r in tt])
        thr = float(np.median(np.concatenate([g, i])))
        best = max(((g < t).sum() + (i >= t).sum()) / (2 * len(g)) for t in np.linspace(0, 1, 1001))
        AT.append({"layers": L, "n": len(tt), "mean_tvd_genuine": round(float(g.mean()), 4),
                   "mean_tvd_impostor": round(float(i.mean()), 4),
                   "worst_margin": round(float(i.min() - g.max()), 4),
                   "auc": round(auc(i, g), 4), "best_threshold_accuracy_pct": round(100 * best, 2),
                   "median_threshold": round(thr, 3)})
    return S, PM, AT


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    RES.mkdir(exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    items = catalogue()
    if a.limit:
        items = items[:: max(1, len(items) // a.limit)][: a.limit]
    print(f"{len(items)} photos from {len({i[0] for i in items})} datasets")

    t_start = time.time()
    with Pool(a.workers) as pool:
        faces = {n: f for n, f in pool.map(_face_job, items, chunksize=8) if f is not None}
    print(f"faces confirmed: {len(faces)} ({time.time() - t_start:.0f}s)")

    print("training detector (Exp. 5 recipe) ...")
    det = train_detector()

    from cryptography.hazmat.primitives import serialization as ser
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from src.quantum_seal import x25519_keypair

    def sk():
        return Ed25519PrivateKey.generate().private_bytes(
            ser.Encoding.Raw, ser.PrivateFormat.Raw, ser.NoEncryption())
    rpk, rsk = x25519_keypair(); _, osk = x25519_keypair()

    jobs = [(k, it, items[(k + 97) % len(items)][2]) for k, it in enumerate(items)]
    # checkpoint: one JSON line per finished photo, so a crash loses nothing
    ckpt = RES / f"exp8_checkpoint_{len(items)}.jsonl"
    A, M, T, done = [], [], [], set()
    if ckpt.exists():
        for line in ckpt.read_text().splitlines():
            ar, mr, tr = json.loads(line)
            A.append(ar); M += mr; T += tr; done.add((ar["dataset"], ar["image"]))
        print(f"resuming: {len(done)} photos already done")
    todo = [j for j in jobs if (j[1][0], j[1][1]) not in done]
    # keys must be fixed across resumes: derive them from a seed file
    keyf = RES / "exp8_keys.json"
    if keyf.exists():
        kk = {k: bytes.fromhex(v) for k, v in json.loads(keyf.read_text()).items()}
    else:
        kk = {"dev": sk(), "att": sk(), "rpk": rpk, "rsk": rsk, "osk": osk}
        keyf.write_text(json.dumps({k: v.hex() for k, v in kk.items()}))
    with Pool(a.workers, initializer=_init,
              initargs=(det, kk["dev"], kk["att"], kk["rpk"], kk["rsk"], kk["osk"], faces)) as pool, \
            open(ckpt, "a") as fh:
        for n, (ar, mr, tr) in enumerate(pool.imap_unordered(_job, todo, chunksize=2), len(done) + 1):
            A.append(ar); M += mr; T += tr
            fh.write(json.dumps([ar, mr, tr]) + "\n"); fh.flush()
            if n % 25 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} photos  ({time.time() - t_start:.0f}s)", flush=True)

    key = lambda r: (r["dataset"], r["image"])  # noqa: E731
    A.sort(key=key); M.sort(key=lambda r: (r["dataset"], r["image"], MANIPS.index(r["manipulation"])))
    T.sort(key=lambda r: (r["dataset"], r["image"], r["layers"]))
    write_csv(RES / "exp8_per_image.csv", A)
    write_csv(RES / "exp8_manipulations.csv", M)
    write_csv(RES / "exp8_attestation_raw.csv", T)
    S, PM, AT = summarise(A, M, T)
    write_csv(RES / "exp8_summary_by_dataset.csv", S)
    write_csv(RES / "exp8_summary_by_manipulation.csv", PM)
    write_csv(RES / "exp8_attestation.csv", AT)
    (RES / "exp8_run_info.json").write_text(json.dumps({
        "photos": len(A), "faces_confirmed": len(faces), "workers": a.workers,
        "seconds": round(time.time() - t_start), "seed": SEED,
        "datasets": {ds: sum(r["dataset"] == ds for r in A) for ds, _, _ in DATASETS}}, indent=2))
    for r in S + PM + AT:
        print(r)


if __name__ == "__main__":
    main()
