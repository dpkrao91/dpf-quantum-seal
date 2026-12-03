"""Experiment 13 (K): feasibility by image size - time, overhead and memory.

A benchmark photograph (Kodak kodim23) is resampled to ten sizes from
128 x 128 to 8K (7680 x 4320, 33 megapixels). For the v1 seal (Ed25519,
public) and the v2 seal (ML-DSA-65, certificate, registry gate) we measure

  * seal, open and tampered-open (destroy) time, median of several runs;
  * container overhead in bytes and as a share of the raw image;
  * peak Python memory of one seal;
  * the time of each primitive on the same pixel buffer (stage breakdown);
  * that a flipped bit still destroys the image at every size.

Out: results/exp13_size_time.csv, exp13_stages.csv, exp13_fit.json,
     paper/figures/fig22_size_time.*
Run: python -m experiments.exp13_size_time           (about 6 minutes, idle CPU)
"""
from __future__ import annotations

import csv
import hashlib
import json
import time
import tracemalloc
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SIZES = [(128, 128), (256, 256), (512, 512), (1024, 1024), (1280, 720), (1920, 1080),
         (2048, 2048), (3840, 2160), (6000, 4000), (7680, 4320)]
NAMES = {(1280, 720): "720p", (1920, 1080): "1080p", (3840, 2160): "4K", (6000, 4000): "24 MP", (7680, 4320): "8K"}


def med(f, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); r = f(); ts.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(ts)), r


def main():
    import cv2
    from PIL import Image

    from experiments.qseal2_core import corr, world
    from src.qseal2 import attacks, naive2, open2, phash, seal2
    from src.quantum_seal import TrustStore, TrustedDevice, naive_decode, open_seal, seal
    from src.quantum_seal.circuit import SealCircuit
    from src.quantum_seal.container import _chacha
    W = world(); se, roots, gate = W["se"], W["roots"], W["gate"]
    dev = TrustedDevice.generate("cam", "ed25519"); trust = TrustStore(); trust.enroll(dev)
    base = np.asarray(Image.open(ROOT / "data" / "kodak" / "kodim23.png").convert("RGB"))
    rng = np.random.default_rng(13)
    rows, stages = [], []
    for (w, h) in SIZES:
        img = np.ascontiguousarray(cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC))
        mp = w * h / 1e6; reps = 9 if mp < 1.2 else (5 if mp < 9 else 3)
        for ver in ("v1", "v2", "v2-single-pass"):
            sp = ver.endswith("single-pass")
            if ver == "v1":
                f_seal = lambda: seal(img, dev)                                   # noqa: E731
                f_open = lambda b: open_seal(b, trust)                            # noqa: E731
                f_naive = naive_decode
            else:
                f_seal = lambda: seal2(img, se, gate=gate, roots=roots, single_pass=sp)  # noqa: E731
                f_open = lambda b: open2(b, roots, gate=gate)                     # noqa: E731
                f_naive = lambda b: naive2(b, gate=gate)                          # noqa: E731
            t_seal, blob = med(f_seal, reps)
            t_open, res = med(lambda: f_open(blob), reps)
            bad = attacks.flip(blob, rng)
            while True:                                   # a flip that leaves the header parsable
                try:
                    nv = f_naive(bad); break
                except Exception:  # noqa: BLE001
                    bad = attacks.flip(blob, rng)
            t_bad, rbad = med(lambda: f_open(bad), max(1, reps // 2))
            tracemalloc.start(); f_seal(); peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
            rows.append({"version": ver, "width": w, "height": h, "megapixels": round(mp, 3),
                         "raw_MB": round(img.nbytes / 1e6, 2),
                         "seal_ms": round(t_seal, 2), "open_ms": round(t_open, 2), "destroy_ms": round(t_bad, 2),
                         "seal_MB_per_s": round(img.nbytes / 1e6 / (t_seal / 1e3), 1),
                         "seal_fps": round(1e3 / t_seal, 1),
                         "overhead_bytes": len(blob) - img.nbytes,
                         "overhead_pct": round(100 * (len(blob) - img.nbytes) / img.nbytes, 4),
                         "peak_mem_x_raw": round(peak / img.nbytes, 2),
                         "authentic_exact": int(res.intact and np.array_equal(res.image, img)),
                         "flip_destroyed": int(not rbad.intact),
                         "flip_lax_corr": round(corr(nv, img, step=max(5, img.size // 400000)), 4)})
            print(rows[-1], flush=True)
        # primitives on the same buffer
        px = img.tobytes(); key, nonce = bytes(32), bytes(16)
        prim = {"SHA3-256 of pixels (digest, mask, asset id)": lambda: hashlib.sha3_256(px).digest(),
                "SHA3-512 of ciphertext (signed message)": lambda: hashlib.sha3_512(px).digest(),
                "ChaCha20": lambda: _chacha(key, nonce, px),
                "perceptual fingerprint": lambda: phash(img),
                "circuit build + fingerprint (8 qubits, 4 layers)":
                    lambda: SealCircuit.from_seed(hashlib.sha3_512(px[:64]).digest(), 8, 4).fingerprint(),
                "ML-DSA-65 sign": lambda: se.sign(b"x" * 64),
                "Ed25519 sign": lambda: dev.sign(b"x" * 64),
                "copy of the buffer": lambda: bytes(bytearray(px))}
        for name, f in prim.items():
            stages.append({"width": w, "height": h, "megapixels": round(mp, 3), "primitive": name,
                           "ms": round(med(f, reps)[0], 3)})
    fit = {}
    for ver in ("v1", "v2", "v2-single-pass"):
        for k in ("seal_ms", "open_ms", "destroy_ms"):
            x = np.array([r["megapixels"] for r in rows if r["version"] == ver])
            y = np.array([r[k] for r in rows if r["version"] == ver])
            b, a = np.polyfit(x, y, 1)
            fit[f"{ver}_{k}"] = {"fixed_ms": round(float(a), 2), "ms_per_megapixel": round(float(b), 2),
                                 "r2": round(float(1 - ((y - (a + b * x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()), 4)}
    out = ROOT / "results"
    for name, data in (("exp13_size_time.csv", rows), ("exp13_stages.csv", stages)):
        with open(out / name, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(data[0])); wr.writeheader(); wr.writerows(data)
    (out / "exp13_fit.json").write_text(json.dumps(fit, indent=2))
    print(fit)
    figure(rows)
    single_pass_check()


def single_pass_check():
    """The 24 Kodak photographs x 11 manipulations x S1-S3 in single-pass mode."""
    import cv2

    from experiments.exp7_kodak_benchmark import manipulate
    from experiments.exp8_large_benchmark import load
    from experiments.exp10_v2_photos import MANIPS, summarise
    from experiments.qseal2_core import seal_matrix, world
    W = world(); A, M = [], []
    files = sorted((ROOT / "data" / "kodak").glob("*.png"))
    for k, f in enumerate(files):
        rng = np.random.default_rng(1300 + k)
        img, donor = load(f), load(files[(k + 1) % len(files)])
        fakes = {}
        for m in MANIPS:
            x, _ = manipulate(m, img, donor, None, rng)
            fakes[m] = np.ascontiguousarray(x if x.shape == img.shape else cv2.resize(x, (img.shape[1], img.shape[0])))
        a, rows = seal_matrix(img, fakes, W, {"t": "sp"}, rng, single_pass=True)
        A.append(a); M += rows
    summ, _ = summarise(A, M, MANIPS)
    with open(ROOT / "results" / "exp13_single_pass_check.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(summ[0])); wr.writeheader(); wr.writerows(summ)
    print({k: (float(v) if isinstance(v, np.floating) else v) for k, v in summ[0].items()})


def figure(rows):
    from experiments.exp7_kodak_benchmark import AQUA, BLUE, GREY, ORANGE, _style
    plt = _style()
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.1))
    for ver, c in (("v1", BLUE), ("v2", AQUA), ("v2-single-pass", ORANGE)):
        rr = [r for r in rows if r["version"] == ver]
        x = [r["megapixels"] for r in rr]
        axs[0].plot(x, [r["seal_ms"] for r in rr], "o-", color=c, ms=3, lw=1.2, label=f"{ver} seal")
        axs[0].plot(x, [r["open_ms"] for r in rr], "s--", color=c, ms=3, lw=1.0, label=f"{ver} open")
        if ver != "v2-single-pass":
            axs[1].plot(x, [r["overhead_pct"] for r in rr], "o-", color=c, ms=3, lw=1.2, label=f"{ver} overhead")
    for ms, lab in ((33.3, "30 fps"), (1000, "1 s")):
        axs[0].axhline(ms, color=GREY, lw=0.8, ls=":"); axs[0].text(0.012, ms * 1.12, lab, fontsize=6.5, color=GREY)
    for ax in axs:
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Image size [megapixels]")
    axs[0].set_ylabel("Time per image [ms]"); axs[1].set_ylabel("Container overhead [% of raw image]")
    axs[0].legend(fontsize=6.5); axs[1].legend(fontsize=6.5)
    fig.tight_layout()
    fd = ROOT / "paper" / "figures"
    fig.savefig(fd / "fig22_size_time.pdf", bbox_inches="tight"); fig.savefig(fd / "fig22_size_time.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
