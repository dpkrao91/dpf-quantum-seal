"""Experiment 11 (J): how many shots does hardware attestation of the v2 seal need?

For 100 photographs of Experiment C (Kodak-24 and the first 76 of BSDS500) the
shallow attestation circuit in the v2 header (8 qubits, 1 layer) is run on a
noise model of IBM's Brisbane processor. The measured distribution is compared
with (a) the circuit's own exact distribution (genuine) and (b) the exact
distribution of the circuit of the same photograph with one pixel changed
(impostor), using the first s shots, s = 64 ... 4096.

Output: results/exp11_attestation_shots.csv (accuracy, AUC, worst margin and
an estimate of QPU seconds per attestation), exp11_attestation_raw.csv.

Run:  python -m experiments.exp11_attestation_shots        (about 5 minutes)
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHOTS = [64, 128, 256, 512, 1024, 2048, 4096]
N = 100
REP_DELAY_S = 250e-6        # default repetition delay of IBM Eagle/Heron devices
JOB_OVERHEAD_S = 2.0        # assumed fixed per-job overhead (queue time excluded)


def main():
    from qiskit import QuantumCircuit, transpile
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime.fake_provider import FakeBrisbane

    from experiments.exp8_large_benchmark import catalogue, load
    from experiments.exp9_real_deepfakes import auc
    from experiments.qseal2_core import world
    from src.qseal2 import seal2
    from src.quantum_seal.circuit import SealCircuit
    from src.quantum_seal.container import _sha3, parse
    W = world()
    backend = FakeBrisbane(); noisy = AerSimulator.from_backend(backend)
    items = catalogue()[:N]
    raw = []
    for k, (_, name, path) in enumerate(items):
        img = load(path)
        h = parse(seal2(img, W["se"])).header
        ac = h["attest_circuit"]
        g = QuantumCircuit.from_qasm_str(ac["qasm"])
        nonce, did = bytes.fromhex(h["nonce"]), bytes.fromhex(h["device_id"])
        d = _sha3(b"qseal-pixels", str(img.shape).encode(), img.tobytes())
        pg = SealCircuit.from_seed(SealCircuit.seed_for(nonce, d, did), 8, 1).probabilities()
        img2 = img.copy(); img2[0, 0, 0] ^= 1
        d2 = _sha3(b"qseal-pixels", str(img2.shape).encode(), img2.tobytes())
        pi = SealCircuit.from_seed(SealCircuit.seed_for(nonce, d2, did), 8, 1).probabilities()
        tq = transpile(g, backend, optimization_level=1, initial_layout=list(range(8)), seed_transpiler=1)
        mem = noisy.run(tq, shots=max(SHOTS), seed_simulator=2026 + k, memory=True).result().get_memory()
        outcomes = np.array([int(m.replace(" ", ""), 2) for m in mem])
        for s in SHOTS:
            q = np.bincount(outcomes[:s], minlength=256) / s
            raw.append({"image": name, "shots": s,
                        "tvd_genuine": round(0.5 * float(np.abs(q - pg).sum()), 4),
                        "tvd_impostor": round(0.5 * float(np.abs(q - pi).sum()), 4)})
        if (k + 1) % 20 == 0:
            print(f"  {k + 1}/{len(items)}", flush=True)
    rows = []
    for s in SHOTS:
        gs = np.array([r["tvd_genuine"] for r in raw if r["shots"] == s])
        im = np.array([r["tvd_impostor"] for r in raw if r["shots"] == s])
        ths = np.unique(np.concatenate([gs, im]))
        acc = max(((gs <= t).mean() + (im > t).mean()) / 2 for t in ths)
        rows.append({"shots": s, "photos": len(gs), "mean_tvd_genuine": round(float(gs.mean()), 4),
                     "mean_tvd_impostor": round(float(im.mean()), 4),
                     "worst_margin": round(float(im.min() - gs.max()), 4),
                     "auc": round(auc(im, gs), 4), "best_threshold_accuracy_pct": round(100 * acc, 2),
                     "est_qpu_seconds_per_attestation": round(JOB_OVERHEAD_S + s * REP_DELAY_S, 2)})
        print(rows[-1])
    out = ROOT / "results"
    for name, data in (("exp11_attestation_shots.csv", rows), ("exp11_attestation_raw.csv", raw)):
        with open(out / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)


if __name__ == "__main__":
    main()
