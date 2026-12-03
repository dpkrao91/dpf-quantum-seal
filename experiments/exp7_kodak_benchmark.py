"""Experiment 7: benchmark evaluation on the Kodak-24 photo set.

Question: on real photographs, what does each layer of the framework do
against realistic deepfake / cheapfake edits?

Dataset
    Kodak Lossless True Color Image Suite: 24 PNG photos, 768x512 or 512x768,
    the standard benchmark of image processing. Put the files in data/kodak/
    (kodim01.png ... kodim24.png). Three photos contain a frontal face that
    OpenCV's Haar face detector finds and its eye detector confirms (kodim04,
    kodim15, kodim18); these get a real face swap (Poisson blending of another
    Kodak face), the others a Poisson-blended region splice.

Manipulations (11)   applied to the published (watermarked) image
    face_swap, copy_move, inpaint_removal, splice_hard, blur_retouch,
    colour_grade, jpeg_q90, resample_x0.5, noise_s2, crop_rescale, one_pixel

Defences compared (per image x manipulation, n = 24 x 11 = 264)
    none            plain PNG, no check
    dpf_provenance  DPF v1.2 Module 1: asset-hash lookup + embedded signature
    dpf_detector    DPF Module 2 (trained as in Exp. 5 on synthetic data);
                    false-positive rate measured on the 24 untouched photos
    qseal S1..S3    quantum seal against three attacker strategies
        S1 in-place ciphertext edit   (stream-cipher malleability, T kept)
        S2 full re-encryption         (attacker recovers K from a public seal,
                                       re-encrypts, recomputes T; signature kept)
        S3 re-seal with own key       (untrusted device)
    qseal restricted  outsider without a recipient key tries to open

Quantum attestation (Part D)
    For L = 1, 2, 4 layers: run the genuine seal circuit on a noisy model of
    IBM Brisbane (FakeBrisbane, 4000 shots) and measure the total-variation
    distance (TVD) to (a) the genuine fingerprint and (b) the fingerprint of
    the same image with one pixel changed. Attestation works if (a) << (b).

Outputs: results/exp7_*.csv and paper/figures/fig10-fig13 (.pdf + .png).
Run:     DPF_NO_CALIBRATION_DELAY=1 python -m experiments.exp7_kodak_benchmark
"""
from __future__ import annotations

import csv
import hashlib
import io
import os
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("DPF_NO_CALIBRATION_DELAY", "1")

import cv2  # noqa: E402
from PIL import Image  # noqa: E402
from skimage.metrics import structural_similarity  # noqa: E402

from src.pipeline import Pipeline  # noqa: E402
from src.quantum_seal import (TrustStore, TrustedDevice, naive_decode,  # noqa: E402
                              open_seal, parse, seal, x25519_keypair)
from src.quantum_seal.circuit import SealCircuit  # noqa: E402
from src.quantum_seal.container import (MAGIC, _aont_mask, _chacha,  # noqa: E402
                                        _sha3, _xor)
from src.watermarking.dwt_svd_hybrid import extract, psnr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KODAK = ROOT / "data" / "kodak"
RES = ROOT / "results"
FIG = ROOT / "paper" / "figures"
META = {"title": "kodak", "creator": "benchmark"}
SEED = 2026

MANIPS = ["face_swap", "copy_move", "inpaint_removal", "splice_hard",
          "blur_retouch", "colour_grade", "jpeg_q90", "resample_x0.5",
          "noise_s2", "crop_rescale", "one_pixel"]
LOCAL = {"face_swap", "copy_move", "inpaint_removal", "splice_hard", "blur_retouch"}


# ============================================================ manipulations
_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades
                                 + "haarcascade_frontalface_default.xml")
_EYES = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")


def face_box(img):
    """Largest Haar face whose upper half contains at least one detected eye."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    ok = []
    for (x, y, w, h) in _CASCADE.detectMultiScale(g, 1.1, 6, minSize=(40, 40)):
        if len(_EYES.detectMultiScale(g[y:y + h // 2 + h // 8, x:x + w], 1.1, 4)):
            ok.append((int(x), int(y), int(w), int(h)))
    return max(ok, key=lambda b: b[2] * b[3]) if ok else None


def centre_box(img, frac=0.28):
    h, w = img.shape[:2]
    bw, bh = int(w * frac), int(h * frac)
    return (w - bw) // 2, (h - bh) // 2, bw, bh


def _clone(dst, src_patch, box):
    x, y, w, h = box
    patch = cv2.resize(src_patch, (w, h), interpolation=cv2.INTER_AREA)
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, (w // 2, h // 2), (int(w * .42), int(h * .48)), 0, 0, 360, 255, -1)
    out = cv2.seamlessClone(cv2.cvtColor(patch, cv2.COLOR_RGB2BGR),
                            cv2.cvtColor(dst, cv2.COLOR_RGB2BGR), mask,
                            (x + w // 2, y + h // 2), cv2.NORMAL_CLONE)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def manipulate(name, img, donor, donor_face, rng):
    h, w = img.shape[:2]
    if name == "face_swap":
        fb = face_box(img)
        if fb is not None and donor_face is not None:
            x, y, bw, bh = donor_face
            return _clone(img, donor[y:y + bh, x:x + bw], fb), "face"
        box = centre_box(img)
        x, y, bw, bh = centre_box(donor)
        return _clone(img, donor[y:y + bh, x:x + bw], box), "region"
    out = img.copy()
    x, y, bw, bh = centre_box(img, 0.2)
    if name == "copy_move":
        out[y:y + bh, x:x + bw] = img[10:10 + bh, 10:10 + bw]
    elif name == "inpaint_removal":
        m = np.zeros((h, w), np.uint8); m[y:y + bh // 2, x:x + bw // 2] = 255
        out = cv2.inpaint(img, m, 5, cv2.INPAINT_TELEA)
    elif name == "splice_hard":
        dx, dy, _, _ = centre_box(donor, 0.2)
        patch = donor[dy:dy + bh, dx:dx + bw]
        if patch.shape[:2] != (bh, bw):          # donor smaller than the region
            patch = cv2.resize(donor, (bw, bh), interpolation=cv2.INTER_AREA)
        out[y:y + bh, x:x + bw] = patch
    elif name == "blur_retouch":
        out[y:y + bh, x:x + bw] = cv2.GaussianBlur(img[y:y + bh, x:x + bw], (15, 15), 0)
    elif name == "colour_grade":
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 1] *= 1.10; hsv[..., 2] += 8
        out = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)
    elif name == "jpeg_q90":
        b = io.BytesIO(); Image.fromarray(img).save(b, "JPEG", quality=90)
        out = np.asarray(Image.open(io.BytesIO(b.getvalue())).convert("RGB")).copy()
    elif name == "resample_x0.5":
        out = cv2.resize(cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA),
                         (w, h), interpolation=cv2.INTER_CUBIC)
    elif name == "noise_s2":
        out = np.clip(img + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)
    elif name == "crop_rescale":
        cy, cx = int(h * .05), int(w * .05)
        out = cv2.resize(img[cy:h - cy, cx:w - cx], (w, h), interpolation=cv2.INTER_CUBIC)
    elif name == "one_pixel":
        out[h // 3, w // 3, 0] = np.uint8((int(out[h // 3, w // 3, 0]) + 1) % 256)
    return out, "global" if name not in LOCAL else "local"


# ============================================================ attacker tools
def build(hb, ct, kcv, sig, ts):
    import struct
    return (MAGIC + struct.pack(">I", len(hb)) + hb + struct.pack(">Q", len(ct)) + ct
            + kcv + struct.pack(">I", len(sig)) + sig + struct.pack(">H", len(ts))
            + b"".join(ts))


def attack_s1(blob, orig, fake):
    p = parse(blob)
    ks = bytes(a ^ b for a, b in zip(orig.tobytes(), fake.tobytes()))
    ct = bytes(a ^ b for a, b in zip(p.ct, ks))           # C' = C xor P xor P'
    return build(p.header_bytes, ct, p.kcv, p.sig, p.ts)


def attack_s2(blob, fake):
    p = parse(blob)
    nonce = bytes.fromhex(p.header["nonce"])
    k = _xor(p.ts[0], _aont_mask(p.header_bytes, p.ct, p.kcv, p.sig))
    ct = _chacha(k, nonce, fake.tobytes())
    t = _xor(k, _aont_mask(p.header_bytes, ct, p.kcv, p.sig))
    return build(p.header_bytes, ct, p.kcv, p.sig, [t])


def ssim(a, b):
    return float(structural_similarity(a, b, channel_axis=2, data_range=255))


# ================================================================== helpers
def load_kodak():
    files = sorted(KODAK.glob("kodim*.png"))
    if len(files) != 24:
        raise SystemExit(f"expected 24 Kodak PNGs in {KODAK}, found {len(files)}")
    return [(f.stem, np.asarray(Image.open(f).convert("RGB")).copy()) for f in files]


def train_detector():
    from data.generate_synthetic import make_authentic, make_manipulated
    from src.detection.detector import FakeDetector, featurise_dataset
    imgs = ([make_authentic(i) for i in range(500)]
            + [make_manipulated(i + 10_000) for i in range(500)])
    y = np.array([0] * 500 + [1] * 500)
    return FakeDetector().fit(featurise_dataset(imgs), y)


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; e = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(100 * max(0, c - e), 1), round(100 * min(1, c + e), 1))


# ===================================================================== main
def main():
    from src.detection.detector import extract_features
    RES.mkdir(exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    kodak = load_kodak()
    faces = {n: face_box(im) for n, im in kodak}
    face_imgs = [n for n, b in faces.items() if b is not None]
    print("faces:", face_imgs)

    print("training detector (Exp. 5 recipe) ...")
    det = train_detector()

    pipe = Pipeline(algorithm="Falcon-512")          # untrained detector: no veto
    dev = TrustedDevice.generate("kodak-camera", alg="ed25519")
    trust = TrustStore(); trust.enroll(dev)
    attacker = TrustedDevice.generate("attacker", alg="ed25519")
    rpk, rsk = x25519_keypair()
    _, outsider_sk = x25519_keypair()

    per_image, rows, examples = [], [], {}
    for idx, (name, img) in enumerate(kodak):
        t0 = time.perf_counter(); pub = pipe.publish(img, META); t_pub = time.perf_counter() - t0
        W = pub.watermarked
        t0 = time.perf_counter(); blob = seal(W, dev, META); t_seal = time.perf_counter() - t0
        t0 = time.perf_counter(); op = open_seal(blob, trust); t_open = time.perf_counter() - t0
        assert op.intact and np.array_equal(op.image, W)
        rblob = seal(W, dev, META, recipients={"newsroom": rpk})
        sig_len = len(pub.signature)
        payload = extract(W, 12 + sig_len + len(__import__("json").dumps(META, sort_keys=True)))
        exp_payload = __import__("src.watermarking.dwt_svd_hybrid", fromlist=["x"]).pack_payload(
            pub.signature, __import__("json").dumps(META, sort_keys=True).encode())
        ber0 = np.mean(np.unpackbits(np.frombuffer(payload, np.uint8))
                       != np.unpackbits(np.frombuffer(exp_payload, np.uint8)))
        auth_score = float(det.predict_proba(extract_features(W).reshape(1, -1))[0])
        raw_score = float(det.predict_proba(extract_features(img).reshape(1, -1))[0])
        per_image.append({
            "image": name, "h": img.shape[0], "w": img.shape[1],
            "face_detected": int(faces[name] is not None),
            "wm_psnr_db": round(psnr(img, W), 2), "wm_ssim": round(ssim(img, W), 4),
            "wm_ber_clean": round(float(ber0), 5),
            "dpf_publish_ms": round(1e3 * t_pub, 1), "qseal_seal_ms": round(1e3 * t_seal, 1),
            "qseal_open_ms": round(1e3 * t_open, 1),
            "container_overhead_bytes": len(blob) - W.nbytes,
            "restricted_owner_opens": int(open_seal(rblob, trust, recipient_sk=rsk).intact),
            "restricted_outsider_opens": int(open_seal(rblob, trust, recipient_sk=outsider_sk).intact),
            "restricted_naive_abs_corr": round(abs(float(np.corrcoef(
                naive_decode(rblob).ravel().astype(float), W.ravel().astype(float))[0, 1])), 4),
            "detector_score_raw": round(raw_score, 4),
            "detector_score_published": round(auth_score, 4),
        })

        donor_name = face_imgs[(face_imgs.index(name) + 1) % len(face_imgs)] if name in face_imgs \
            else kodak[(idx + 7) % 24][0]
        donor = dict(kodak)[donor_name]
        donor_face = faces.get(donor_name)
        for m in MANIPS:
            fake, kind = manipulate(m, W, donor, donor_face, rng)
            v = pipe.verify(fake, META)
            try:
                got = extract(fake, len(exp_payload))
                ber = float(np.mean(np.unpackbits(np.frombuffer(got, np.uint8))
                                    != np.unpackbits(np.frombuffer(exp_payload, np.uint8))))
            except Exception:  # noqa: BLE001
                ber = 0.5
            score = float(det.predict_proba(extract_features(fake).reshape(1, -1))[0])
            b1, b2 = attack_s1(blob, W, fake), attack_s2(blob, fake)
            b3 = seal(fake, attacker, META)
            r1, r2, r3 = open_seal(b1, trust), open_seal(b2, trust), open_seal(b3, trust)
            n1, n2 = naive_decode(b1), naive_decode(b2)
            rows.append({
                "image": name, "manipulation": m, "kind": kind,
                "ssim_vs_published": round(ssim(W, fake), 4),
                "psnr_vs_published": round(psnr(W, fake), 2),
                "none_detected": 0,
                "dpf_provenance_detected": int(not v.provenance_confirmed),
                "watermark_ber": round(ber, 4),
                "detector_score": round(score, 4),
                "detector_detected": int(score > 0.5),
                "s1_destroyed": int(not r1.intact),
                "s1_naive_ssim_to_fake": round(ssim(n1, fake), 4),
                "s2_destroyed": int(not r2.intact),
                "s2_naive_ssim_to_fake": round(ssim(n2, fake), 4),
                "s2_sig_check_failed": int(not r2.checks.get("signature", False)),
                "s2_circuit_check_failed": int(not r2.checks.get("quantum_circuit", False)),
                "s2_aont_check_failed": int(not r2.checks.get("aont_key", False)),
                "s3_destroyed": int(not r3.intact),
                "viewer_output_ssim_to_fake": round(ssim(r1.image, fake), 4),
            })
            if (m == "face_swap" and kind == "face" and "face" not in examples) or \
               (m == "splice_hard" and "splice" not in examples):
                examples["face" if m == "face_swap" else "splice"] = dict(
                    name=name, W=W, fake=fake, naive1=n1, viewer=r1.image, naive2=n2)
        print(f"{name}: done ({idx + 1}/24)")

    write_csv(RES / "exp7_per_image.csv", per_image)
    write_csv(RES / "exp7_manipulations.csv", rows)

    # ---------------------------------------------------- summary per manip
    summ = []
    auth_fp = sum(r["detector_score_published"] > 0.5 for r in per_image)
    for m in MANIPS + ["ALL"]:
        rr = [r for r in rows if m == "ALL" or r["manipulation"] == m]
        n = len(rr)
        def pct(key):
            return round(100 * sum(r[key] for r in rr) / n, 1)
        summ.append({
            "manipulation": m, "n": n,
            "mean_ssim_vs_published": round(float(np.mean([r["ssim_vs_published"] for r in rr])), 4),
            "none_pct": 0.0,
            "dpf_provenance_pct": pct("dpf_provenance_detected"),
            "dpf_detector_pct": pct("detector_detected"),
            "dpf_detector_ci": "%s-%s" % wilson(sum(r["detector_detected"] for r in rr), n),
            "qseal_s1_pct": pct("s1_destroyed"), "qseal_s2_pct": pct("s2_destroyed"),
            "qseal_s3_pct": pct("s3_destroyed"),
            "qseal_ci": "%s-%s" % wilson(sum(r["s1_destroyed"] * r["s2_destroyed"] * r["s3_destroyed"] for r in rr), n),
            "watermark_mean_ber": round(float(np.mean([r["watermark_ber"] for r in rr])), 3),
            "s1_naive_mean_ssim": round(float(np.mean([r["s1_naive_ssim_to_fake"] for r in rr])), 4),
            "s2_naive_mean_ssim": round(float(np.mean([r["s2_naive_ssim_to_fake"] for r in rr])), 4),
            "s2_sig_fail_pct": pct("s2_sig_check_failed"),
            "s2_circuit_fail_pct": pct("s2_circuit_check_failed"),
        })
    summ[-1]["detector_fpr_on_authentic_pct"] = round(100 * auth_fp / 24, 1)
    for s in summ[:-1]:
        s["detector_fpr_on_authentic_pct"] = ""
    write_csv(RES / "exp7_summary.csv", summ)

    # ------------------------------------------------- Part D: attestation
    att = attestation(kodak, pipe, dev)
    write_csv(RES / "exp7_attestation.csv", att)

    figures(summ, per_image, rows, examples, att)
    print("done")


# ========================================================= Part D
def tvd(counts, p, n):
    shots = sum(counts.values())
    q = np.zeros(2 ** n)
    for b, c in counts.items():
        q[int(b.replace(" ", ""), 2)] += c / shots
    return 0.5 * float(np.abs(q - p).sum())


def attestation(kodak, pipe, dev):
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime.fake_provider import FakeBrisbane
    backend = FakeBrisbane()
    noisy = AerSimulator.from_backend(backend)
    ideal = AerSimulator()
    out = []
    for L in (1, 2, 4):
        for k, (name, img) in enumerate(kodak):
            nonce = hashlib.sha3_256(f"att{k}".encode()).digest()[:16]
            d = _sha3(b"qseal-pixels", str(img.shape).encode(), img.tobytes())
            img2 = img.copy(); img2[0, 0, 0] ^= 1
            d2 = _sha3(b"qseal-pixels", str(img2.shape).encode(), img2.tobytes())
            g = SealCircuit.from_seed(SealCircuit.seed_for(nonce, d, dev.device_id), 8, L)
            im = SealCircuit.from_seed(SealCircuit.seed_for(nonce, d2, dev.device_id), 8, L)
            pg, pi = g.probabilities(), im.probabilities()
            tq = transpile(g.to_qiskit(), backend, optimization_level=1,
                           initial_layout=list(range(8)), seed_transpiler=1)
            cn = noisy.run(tq, shots=4000, seed_simulator=SEED + k).result().get_counts()
            ci = ideal.run(g.to_qiskit(), shots=4000, seed_simulator=SEED + k).result().get_counts()
            unif = np.full(256, 1 / 256)
            out.append({"layers": L, "image": name,
                        "two_qubit_gates": int(tq.count_ops().get("ecr", 0)),
                        "tvd_ideal_shots_genuine": round(tvd(ci, pg, 8), 4),
                        "tvd_noisy_genuine": round(tvd(cn, pg, 8), 4),
                        "tvd_noisy_impostor": round(tvd(cn, pi, 8), 4),
                        "tvd_genuine_vs_impostor_exact": round(0.5 * float(np.abs(pg - pi).sum()), 4),
                        "tvd_genuine_vs_uniform": round(0.5 * float(np.abs(pg - unif).sum()), 4)})
        print(f"attestation L={L} done")
    return out


# ========================================================= figures
BLUE, ORANGE, AQUA, GREY, INK, INK2 = "#2a78d6", "#eb6834", "#1baf7a", "#a3a29c", "#0b0b0b", "#52514e"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": GREY, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.grid": True, "grid.color": "#e6e5e0",
                         "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                         "pdf.fonttype": 42, "savefig.dpi": 200})
    return plt


def _save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")


def figures(summ, per_image, rows, ex, att):
    plt = _style()
    labels = {"face_swap": "Face swap / splice", "copy_move": "Copy-move",
              "inpaint_removal": "Object removal", "splice_hard": "Hard splice",
              "blur_retouch": "Blur retouch", "colour_grade": "Colour grade",
              "jpeg_q90": "JPEG Q90", "resample_x0.5": "Resample x0.5",
              "noise_s2": "Noise σ=2", "crop_rescale": "Crop 5% + rescale",
              "one_pixel": "One pixel ±1"}
    S = [s for s in summ if s["manipulation"] != "ALL"]

    # fig10: detection rate per manipulation, grouped horizontal bars
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    y = np.arange(len(S)); hgt = 0.26
    series = [("dpf_detector_pct", "DPF detector (Module 2)", GREY),
              ("dpf_provenance_pct", "DPF provenance (Module 1)", BLUE),
              ("qseal_s1_pct", "Quantum seal (all strategies)", AQUA)]
    for j, (k, lab, c) in enumerate(series):
        vals = [min(s[k], s["qseal_s2_pct"], s["qseal_s3_pct"]) if k == "qseal_s1_pct" else s[k] for s in S]
        ax.barh(y + (j - 1) * hgt, vals, hgt * 0.9, color=c, label=lab)
    ax.set_yticks(y, [labels[s["manipulation"]] for s in S]); ax.invert_yaxis()
    ax.set_xlim(0, 105); ax.set_xlabel("Manipulations caught (%), n = 24 photos each")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8)
    ax.grid(axis="y", visible=False)
    _save(fig, "fig10_kodak_detection"); plt.close(fig)

    # fig11: example strip
    for key in ("face", "splice"):
        if key not in ex:
            continue
        e = ex[key]
        fig, axs = plt.subplots(1, 4, figsize=(9, 2.6))
        tiles = [(e["W"], "Published (sealed)"), (e["fake"], f"Manipulated ({key})"),
                 (e["naive2"], "Attacker re-encrypts:\nnaive viewer"),
                 (e["viewer"], "Quantum-seal viewer\n(destroyed)")]
        for a, (im, t) in zip(axs, tiles):
            a.imshow(im); a.set_title(t, fontsize=8, color=INK); a.axis("off")
        fig.suptitle(e["name"], fontsize=8, color=INK2, y=0.02)
        _save(fig, f"fig11_kodak_example_{key}"); plt.close(fig)

    # fig12: subtlety vs detector score
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    loc = [r for r in rows if r["kind"] != "global"]
    glo = [r for r in rows if r["kind"] == "global"]
    ax.scatter([r["ssim_vs_published"] for r in glo], [r["detector_score"] for r in glo],
               s=14, color=BLUE, edgecolor="white", linewidth=0.6, label="global edits")
    ax.scatter([r["ssim_vs_published"] for r in loc], [r["detector_score"] for r in loc],
               s=14, color=ORANGE, edgecolor="white", linewidth=0.6, label="local edits")
    ax.scatter([1.0] * len(per_image), [r["detector_score_published"] for r in per_image],
               s=22, marker="D", color=AQUA, edgecolor="white", linewidth=0.6,
               label="untouched photos")
    ax.axhline(0.5, color=INK2, lw=0.8, ls="--")
    ax.text(0.505, 0.52, "decision threshold", fontsize=7, color=INK2, transform=ax.get_yaxis_transform())
    ax.set_xlabel("SSIM of manipulated vs published image"); ax.set_ylabel("Detector score (P fake)")
    ax.set_ylim(-0.03, 1.03)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7)
    _save(fig, "fig12_kodak_detector"); plt.close(fig)

    # fig13: attestation TVD
    fig, axs = plt.subplots(1, 3, figsize=(8, 2.8), sharey=True)
    for a, L in zip(axs, (1, 2, 4)):
        rr = [r for r in att if r["layers"] == L]
        g = [r["tvd_noisy_genuine"] for r in rr]; i = [r["tvd_noisy_impostor"] for r in rr]
        bins = np.linspace(0, 1, 41)
        a.hist(g, bins, color=AQUA, label="genuine fingerprint")
        a.hist(i, bins, color=ORANGE, alpha=0.85, label="1-pixel-changed fingerprint")
        a.set_title(f"{L} layer{'s' if L > 1 else ''} ({rr[0]['two_qubit_gates']} ECR gates)",
                    fontsize=8, color=INK)
        a.set_xlabel("TVD to noisy hardware counts")
    axs[0].set_ylabel("Photos"); axs[0].legend(fontsize=7, loc="upper right")
    _save(fig, "fig13_quantum_attestation"); plt.close(fig)


if __name__ == "__main__":
    main()
