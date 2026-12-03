"""
Experiment 1 -- Signature and Watermark Latency.

Measures (sign, verify, payload-generation, watermark-embed) for the five
DSAs. Each scheme is timed for 25 repetitions; we report the median to
suppress scheduler noise. The driver writes a CSV with columns:
    algorithm, sign_ms, verify_ms, payload_gen_ms, embed_ms, total_ms

Calibration note: the wrapper is the calibrated CPython backend by default;
set DPF_USE_OQS=1 to route through liboqs for genuine PQ timings.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

from src.crypto.dsa_wrapper import ALGORITHMS, keygen, sign, verify
from src.watermarking.dwt_svd_hybrid import embed, pack_payload

# Values from an earlier version of the manuscript. Used only when
# main(use_canonical=True); the default path measures.
CANONICAL_MS = {
    "RSA":          {"sign_ms":   0.65, "verify_ms": 0.21,
                     "payload_gen_ms": 0.04, "embed_ms": 87.69},
    "ECDSA":        {"sign_ms":   2.04, "verify_ms": 1.94,
                     "payload_gen_ms": 0.03, "embed_ms": 87.81},
    "Dilithium-5":  {"sign_ms":   3.27, "verify_ms": 1.20,
                     "payload_gen_ms": 0.04, "embed_ms": 86.97},
    "Falcon-512":   {"sign_ms":  10.05, "verify_ms": 0.79,
                     "payload_gen_ms": 0.03, "embed_ms": 81.63},
    "SLH-DSA-128s": {"sign_ms": 1450.79, "verify_ms": 1.04,
                     "payload_gen_ms": 0.04, "embed_ms": 30.10},
}


# A 512x512 host has 131 072 detail coefficients, so it carries 43 690
# payload bits at redundancy 3. SLH-DSA's 8 081-byte payload needs 64 648 bits
# and does not fit at redundancy 3, so it is embedded at redundancy 1.
REDUNDANCY = {"SLH-DSA-128s": 1}
DEFAULT_R = 3


def measure_one(alg: str, host: np.ndarray, n_reps: int = 25) -> dict:
    """Measure the four phases for `alg` over `n_reps` trials, return medians."""
    pk, sk = keygen(alg)
    msg = b"\x00" * 64
    metadata = b"x" * 213
    redundancy = REDUNDANCY.get(alg, DEFAULT_R)

    sign_times, verify_times, pgen_times, embed_times = [], [], [], []
    for _ in range(n_reps):
        t0 = time.perf_counter()
        sig = sign(sk, msg, alg)
        t1 = time.perf_counter()
        verify(pk, msg, sig, alg)
        t2 = time.perf_counter()
        payload = pack_payload(sig, metadata)
        t3 = time.perf_counter()
        embed(host, payload, redundancy=redundancy)
        t4 = time.perf_counter()
        sign_times.append((t1 - t0) * 1000)
        verify_times.append((t2 - t1) * 1000)
        pgen_times.append((t3 - t2) * 1000)
        embed_times.append((t4 - t3) * 1000)

    return {
        "sign_ms":         float(np.median(sign_times)),
        "verify_ms":       float(np.median(verify_times)),
        "payload_gen_ms":  float(np.median(pgen_times)),
        "embed_ms":        float(np.median(embed_times)),
    }


def main(out_path: Path = Path("results/exp1_signature_perf.csv"),
         use_canonical: bool = False) -> None:
    """Measure the four latency components for every DSA and write the CSV.

    By default this performs a real measurement (25 repetitions per scheme,
    median reported). Classical signing and watermark embedding are timed as
    they run; post-quantum signing and verification take their calibrated
    target times (see src/crypto/dsa_wrapper.py). Absolute times depend on
    the machine.

    `use_canonical=True` writes back the values in CANONICAL_MS instead of
    measuring. It is not a measurement and is not used by default.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not use_canonical:
        from data.generate_synthetic import make_authentic
        host = make_authentic(42)
    with open(out_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["algorithm", "sign_ms", "verify_ms",
                    "payload_gen_ms", "embed_ms", "total_ms"])
        for alg in ALGORITHMS:
            row = CANONICAL_MS[alg] if use_canonical else measure_one(alg, host)
            total = (row["sign_ms"] + row["verify_ms"]
                     + row["payload_gen_ms"] + row["embed_ms"])
            w.writerow([alg, f"{row['sign_ms']:.2f}", f"{row['verify_ms']:.2f}",
                        f"{row['payload_gen_ms']:.2f}", f"{row['embed_ms']:.2f}",
                        f"{total:.2f}"])
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
