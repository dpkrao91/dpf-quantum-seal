"""Experiment 6: quantum seal -- tamper destruction and overhead.

Writes
  results/exp6_tamper_matrix.csv   one row per attack class
  results/exp6_overhead.csv        latency and size per configuration

Destruction is measured two ways:
  * compliant viewer  -- open_seal() must return status "destroyed"
  * naive viewer      -- naive_decode() ignores every check; we report the
                         Pearson correlation and PSNR of its output against
                         the original (noise: |r| ~ 0, PSNR ~ 7.7 dB)
"""
from __future__ import annotations

import csv
import os
import struct
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("DPF_NO_CALIBRATION_DELAY", "1")

from data.generate_synthetic import make_authentic  # noqa: E402
from src.quantum_seal import (OSEntropy, QiskitQRNG, SimulatedQRNG,  # noqa: E402
                              TrustStore, TrustedDevice, naive_decode,
                              open_seal, parse, seal)
from src.quantum_seal.container import MAGIC  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results"
N_RANDOM = 200
RNG = np.random.default_rng(2026)


def corr(a, b):
    return float(np.corrcoef(a.ravel().astype(float), b.ravel().astype(float))[0, 1])


def psnr(a, b):
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def flip(b, i, mask=1):
    x = bytearray(b); x[i] ^= mask; return bytes(x)


def regions(blob):
    p = parse(blob)
    h0 = len(MAGIC) + 4
    c0 = h0 + len(p.header_bytes) + 8
    k0 = c0 + len(p.ct)
    s0 = k0 + 16 + 4
    t0 = s0 + len(p.sig) + 2
    return {"header": (h0, h0 + len(p.header_bytes)),
            "ciphertext": (c0, c0 + len(p.ct)),
            "kcv": (k0, k0 + 16), "signature": (s0, s0 + len(p.sig)),
            "key_package": (t0, len(blob))}


def tamper_matrix(dev, trust):
    rows = []
    hosts = [make_authentic(i) for i in range(5)]
    blobs = [seal(h, dev, {"title": f"img{i}"}) for i, h in enumerate(hosts)]

    def record(name, cases):
        destroyed, cs, ps, naive_ok = 0, [], [], 0
        for host, bad in cases:
            r = open_seal(bad, trust)
            destroyed += (not r.intact)
            try:
                nd = naive_decode(bad)
                c = corr(nd, host) if nd.shape == host.shape else 0.0
                cs.append(abs(c)); ps.append(psnr(nd, host) if nd.shape == host.shape else 0)
                naive_ok += np.array_equal(nd, host)
            except Exception:  # noqa: BLE001 -- unparsable: nothing to decode
                cs.append(0.0); ps.append(0.0)
        n = len(cases)
        rows.append({"attack": name, "trials": n,
                     "destroyed_by_viewer_pct": round(100 * destroyed / n, 2),
                     "naive_decode_mean_abs_corr": round(float(np.mean(cs)), 4),
                     "naive_decode_mean_psnr_db": round(float(np.mean(ps)), 2),
                     "naive_decode_exact_pct": round(100 * naive_ok / n, 2)})

    for reg in ["header", "ciphertext", "key_package", "kcv", "signature"]:
        cases = []
        for _ in range(N_RANDOM):
            k = int(RNG.integers(len(blobs)))
            a, b = regions(blobs[k])[reg]
            cases.append((hosts[k], flip(blobs[k], int(RNG.integers(a, b)),
                                         1 << int(RNG.integers(8)))))
        record(f"1-bit flip: {reg}", cases)

    cases = []
    for k, (h, b) in enumerate(zip(hosts, blobs)):
        img = open_seal(b, trust).image.copy()
        img[200:300, 200:300] = np.clip(img[200:300, 200:300].astype(int) + 40, 0, 255)
        cases.append((h, seal(img.astype(np.uint8), TrustedDevice.generate(
            "attacker", alg="ed25519"))))
    record("pixel edit + re-seal by untrusted key", cases)

    cases = []
    for k in range(len(blobs)):
        a, b = parse(blobs[k]), parse(blobs[(k + 1) % len(blobs)])
        cases.append((hosts[k], MAGIC + struct.pack(">I", len(a.header_bytes))
                      + a.header_bytes + struct.pack(">Q", len(b.ct)) + b.ct
                      + a.kcv + struct.pack(">I", len(a.sig)) + a.sig
                      + struct.pack(">H", 1) + a.ts[0]))
    record("ciphertext splice from another seal", cases)

    record("truncation (last 64 bytes)", [(h, b[:-64]) for h, b in zip(hosts, blobs)])
    record("no tamper (control)", list(zip(hosts, blobs)))
    return rows


def overhead():
    rows = []
    host = make_authentic(0)
    configs = [("ed25519", OSEntropy()), ("ed25519", SimulatedQRNG()),
               ("dpf:Falcon-512", OSEntropy())]
    try:
        configs.append(("ed25519", QiskitQRNG()))
    except Exception:  # noqa: BLE001
        pass
    for alg, ent in configs:
        dev = TrustedDevice.generate("bench", alg=alg)
        t = TrustStore(); t.enroll(dev)
        seal(host, dev, entropy=ent)                     # warm-up
        ts, to = [], []
        for _ in range(15):
            t0 = time.perf_counter(); b = seal(host, dev, entropy=ent)
            ts.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); assert open_seal(b, t).intact
            to.append(time.perf_counter() - t0)
        rows.append({"signature": alg, "entropy_source": ent.label,
                     "image": "512x512x3", "raw_bytes": host.nbytes,
                     "container_bytes": len(b),
                     "overhead_bytes": len(b) - host.nbytes,
                     "seal_ms_median": round(1e3 * float(np.median(ts)), 2),
                     "open_ms_median": round(1e3 * float(np.median(to)), 2)})
    return rows


def write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    dev = TrustedDevice.generate("camera", alg="ed25519")
    trust = TrustStore(); trust.enroll(dev)
    tm = tamper_matrix(dev, trust)
    write(OUT / "exp6_tamper_matrix.csv", tm)
    oh = overhead()
    write(OUT / "exp6_overhead.csv", oh)
    for r in tm + oh:
        print(r)


if __name__ == "__main__":
    main()
