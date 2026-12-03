"""Experiment 15: image-bound circuits and quantum entropy across IBM device models.

Quantum-focused study used by the npj Quantum Information manuscript. It does not
repeat the tamper experiments (6-14); it asks how the quantum parts of the seal
behave across devices, depths and register sizes.

Part A  Cross-device attestation. 50 photographs (Kodak-24 and the first 26 of
        BSDS500), circuits with n = 8 qubits and L = 1..4 layers, run on the noise
        models of six IBM processors (three Eagle with ECR gates, three Heron with
        CZ gates), 2048 shots each, on the best 8-qubit line of each device.
        For every run: TVD to the genuine and to the one-pixel impostor
        distribution, the measured circuit fidelity by linear cross-entropy, and
        the fidelity predicted from the device's calibrated gate and readout
        errors.
Part B  Register size. L = 1, n = 4, 6, 8, 10, 12 qubits, 30 photographs, two
        devices (Brisbane, Torino), 2048 shots.
Part C  Distinctness of ideal distributions. Exact output distributions for all
        723 photographs (n = 8, L = 1 and 4); TVD between every pair of different
        photographs and between each photograph and its one-pixel variant.
Part D  Entropy across devices. Eight Hadamard qubits on each device model,
        2^18 raw bits; min-entropy estimate, health tests, raw bits per key.

Outputs: results/exp15_attestation_devices.csv, exp15_attestation_summary.csv,
exp15_register_size.csv, exp15_distinctness.csv, exp15_entropy_devices.csv,
exp15_run_info.json; figure paper/figures/fig25_devices.pdf.

Run:  python -m experiments.exp15_quantum_devices          (about 40 minutes on two cores)
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import warnings
warnings.filterwarnings("ignore", message="Providing `coupling_map`")

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DEVICES = ["FakeBrisbane", "FakeSherbrooke", "FakeKyiv", "FakeTorino", "FakeFez", "FakeMarrakesh"]
FAMILY = {"FakeBrisbane": "Eagle", "FakeSherbrooke": "Eagle", "FakeKyiv": "Eagle",
          "FakeTorino": "Heron", "FakeFez": "Heron", "FakeMarrakesh": "Heron"}
SHOTS = 2048
N_PHOTOS = 50
N_PHOTOS_B = 30
LAYERS = [1, 2, 3, 4]
QUBITS = [4, 6, 8, 10, 12]
DID = bytes(16)


def _digest(img):
    from src.quantum_seal.container import _sha3
    return _sha3(b"qseal-pixels", str(img.shape).encode(), img.tobytes())


def _probs(img, name, n, L):
    from src.quantum_seal.circuit import SealCircuit
    nonce = _sha3n(name)
    return SealCircuit.from_seed(SealCircuit.seed_for(nonce, _digest(img), DID), n, L)


def _sha3n(name):
    import hashlib
    return hashlib.sha3_256(name.encode()).digest()[:16]


def _variant(img):
    v = img.copy()
    v[0, 0, 0] = v[0, 0, 0] + 1 if v[0, 0, 0] < 255 else 254
    return v


def tvd(q, p):
    return 0.5 * float(np.abs(q - p).sum())


def xeb_fidelity(q, p):
    """Linear cross-entropy estimate of circuit fidelity, normalised so that the
    ideal sampler gives 1 and the uniform distribution gives 0."""
    d = len(p)
    num = d * float(np.dot(q, p)) - 1.0
    den = d * float(np.dot(p, p)) - 1.0
    return num / den if den > 1e-12 else float("nan")


def best_line(backend, n):
    """Connected path of n physical qubits with the highest product of
    (1 - two-qubit error) along its edges and (1 - readout error) on its nodes."""
    t = backend.target
    two_q = [g for g in ("ecr", "cz", "cx") if g in t.operation_names][0]
    err = {}
    for qargs, props in t[two_q].items():
        if props is not None and props.error is not None:
            a, b = qargs
            err[(a, b)] = min(err.get((a, b), 1.0), props.error)
            err[(b, a)] = min(err.get((b, a), 1.0), props.error)
    ro = {q[0]: (p.error if p is not None and p.error is not None else 0.05) for q, p in t["measure"].items()}
    adj = {}
    for (a, b) in err:
        adj.setdefault(a, set()).add(b)
    best = (-1.0, None)

    def dfs(path, score):
        nonlocal best
        if len(path) == n:
            if score > best[0]:
                best = (score, list(path))
            return
        for nb in adj.get(path[-1], ()):
            if nb not in path:
                e = err[(path[-1], nb)]
                if e < 0.5:
                    dfs(path + [nb], score * (1 - e) * (1 - ro.get(nb, 0.05)))
    for start in adj:
        dfs([start], 1 - ro.get(start, 0.05))
    return best[1], two_q


def line_transpile(qc, backend, line):
    """Transpile onto the chosen line only, so routing uses no other qubits."""
    from qiskit import transpile
    from qiskit.transpiler import CouplingMap
    edges = [(a, b) for a, b in zip(line, line[1:])] + [(b, a) for a, b in zip(line, line[1:])]
    return transpile(qc, backend=backend, coupling_map=CouplingMap(edges), initial_layout=line,
                     optimization_level=1, seed_transpiler=1)


def predicted_fidelity(tq, backend):
    """Product of (1 - error) over all gates and measurements of a transpiled circuit."""
    t = backend.target
    f = 1.0
    for ins in tq.data:
        name = ins.operation.name
        if name in ("barrier", "delay") or name not in t.operation_names:
            continue
        qargs = tuple(tq.find_bit(q).index for q in ins.qubits)
        props = t[name].get(qargs)
        if props is not None and props.error is not None:
            f *= 1 - props.error
    return f


def run_device_job(dev_name):
    from experiments.exp8_large_benchmark import catalogue, load
    photos = [(ds, name, load(path)) for ds, name, path in catalogue()[:N_PHOTOS]]
    a, b, d = [], [], []
    run_device(dev_name, photos, a, b, d)
    return a, b, d


def run_device(dev_name, photos, rows_a, rows_b, rows_d):
    from qiskit import QuantumCircuit, transpile
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime import fake_provider
    from src.quantum_seal import qentropy as qe
    backend = getattr(fake_provider, dev_name)()
    sim = AerSimulator.from_backend(backend, method="density_matrix")
    sim_sv = AerSimulator.from_backend(backend, method="statevector")
    line, two_q = best_line(backend, 8)
    t0 = time.time()
    # ---------------- Part A
    for k, (ds, name, img) in enumerate(photos):
        var = _variant(img)
        for L in LAYERS:
            g = _probs(img, name, 8, L)
            p, pi = g.probabilities(), _probs(var, name, 8, L).probabilities()
            tq = line_transpile(QuantumCircuit.from_qasm_str(g.to_qasm()), backend, line)
            counts = sim.run(tq, shots=SHOTS, seed_simulator=1000 * k + L).result().get_counts()
            q = np.zeros(256)
            for b, c in counts.items():
                q[int(b.replace(" ", ""), 2)] += c / SHOTS
            ops = tq.count_ops()
            rows_a.append({"device": dev_name[4:], "family": FAMILY[dev_name], "dataset": ds, "image": name,
                           "layers": L, "two_qubit_gates": int(ops.get(two_q, 0)), "depth": tq.depth(),
                           "tvd_genuine": round(tvd(q, p), 4), "tvd_impostor": round(tvd(q, pi), 4),
                           "margin": round(tvd(q, pi) - tvd(q, p), 4),
                           "fidelity_xeb": round(xeb_fidelity(q, p), 4),
                           "fidelity_predicted": round(predicted_fidelity(tq, backend), 4)})
    # ---------------- Part B (two devices only)
    if dev_name in ("FakeBrisbane", "FakeTorino"):
        for n in QUBITS:
            ln, _ = best_line(backend, n)
            for k, (ds, name, img) in enumerate(photos[:N_PHOTOS_B]):
                g = _probs(img, name, n, 1)
                p, pi = g.probabilities(), _probs(_variant(img), name, n, 1).probabilities()
                tq = line_transpile(QuantumCircuit.from_qasm_str(g.to_qasm()), backend, ln)
                counts = (sim if n <= 10 else sim_sv).run(tq, shots=SHOTS, seed_simulator=7000 + 100 * n + k).result().get_counts()
                q = np.zeros(2 ** n)
                for b, c in counts.items():
                    q[int(b.replace(" ", ""), 2)] += c / SHOTS
                rows_b.append({"device": dev_name[4:], "qubits": n, "image": name,
                               "two_qubit_gates": int(tq.count_ops().get(two_q, 0)),
                               "tvd_genuine": round(tvd(q, p), 4), "tvd_impostor": round(tvd(q, pi), 4),
                               "margin": round(tvd(q, pi) - tvd(q, p), 4),
                               "fidelity_xeb": round(xeb_fidelity(q, p), 4),
                               "fidelity_predicted": round(predicted_fidelity(tq, backend), 4),
                               "classical_states": 2 ** n})
    # ---------------- Part D
    qc = QuantumCircuit(8, 8); qc.h(range(8)); qc.measure(range(8), range(8))
    tq = line_transpile(qc, backend, line)
    mem = sim_sv.run(tq, shots=(1 << 18) // 8, seed_simulator=99, memory=True).result().get_memory()
    bits = np.frombuffer("".join(m.replace(" ", "") for m in mem).encode(), np.uint8) - 48
    a = qe.assess(bits, 8)
    h = a["h_min_per_bit"]
    hl = qe.health(bits, h)
    per_q = bits.reshape(-1, 8).mean(axis=0)
    rows_d.append({"device": dev_name[4:], "family": FAMILY[dev_name], "raw_bits": len(bits),
                   "h_min_per_bit": round(h, 4), "h_mcv_bit": round(a["h_mcv_bit"], 4),
                   "h_markov_bit": round(a["h_markov_bit"], 4), "h_mcv_byte_per_bit": round(a["h_mcv_byte_per_bit"], 4),
                   "h_worst_qubit": round(a["h_worst_qubit"], 4),
                   "p1_min": round(float(per_q.min()), 4), "p1_max": round(float(per_q.max()), 4),
                   "rct_alarms": hl["rct_alarms"], "apt_alarms": hl["apt_alarms"],
                   "raw_bits_per_key": int(np.ceil((256 + 64) / h)),
                   "shots_per_key": int(np.ceil(np.ceil((256 + 64) / h) / 8))})
    print(f"{dev_name}: line {line}, {time.time() - t0:.0f} s", flush=True)


def distinctness(catalogue, load):
    rows = []
    items = catalogue()
    for L in (1, 4):
        P, V = [], []
        for ds, name, path in items:
            img = load(path)
            P.append(_probs(img, name, 8, L).probabilities())
            V.append(_probs(_variant(img), name, 8, L).probabilities())
        P, V = np.array(P), np.array(V)
        n = len(P)
        pair = []
        for i in range(n):
            pair.append(0.5 * np.abs(P[i + 1:] - P[i]).sum(axis=1))
        pair = np.concatenate(pair)
        own = 0.5 * np.abs(P - V).sum(axis=1)
        pt = P.max(axis=1)
        rows.append({"layers": L, "photos": n, "pairs": len(pair),
                     "pair_tvd_min": round(float(pair.min()), 4), "pair_tvd_median": round(float(np.median(pair)), 4),
                     "variant_tvd_min": round(float(own.min()), 4), "variant_tvd_median": round(float(np.median(own)), 4),
                     "max_prob_median": round(float(np.median(pt)), 4),
                     "collision_sum_median": round(float(np.median((P ** 2).sum(axis=1)) * 256), 4)})
    return rows


def summarise(rows_a):
    out = []
    keys = sorted({(r["device"], r["family"], r["layers"]) for r in rows_a}, key=lambda x: (x[1], x[0], x[2]))
    for dev, fam, L in keys:
        r = [x for x in rows_a if x["device"] == dev and x["layers"] == L]
        g = np.array([x["tvd_genuine"] for x in r]); i = np.array([x["tvd_impostor"] for x in r])
        m = i - g
        thr = sorted(set(g) | set(i))
        acc = max(((g <= t).sum() + (i > t).sum()) / (2 * len(r)) for t in thr)
        out.append({"device": dev, "family": fam, "layers": L, "photos": len(r),
                    "two_qubit_gates": int(np.median([x["two_qubit_gates"] for x in r])),
                    "fidelity_predicted": round(float(np.median([x["fidelity_predicted"] for x in r])), 3),
                    "fidelity_xeb": round(float(np.median([x["fidelity_xeb"] for x in r])), 3),
                    "tvd_genuine": round(float(g.mean()), 3), "tvd_impostor": round(float(i.mean()), 3),
                    "margin_median": round(float(np.median(m)), 3), "margin_min": round(float(m.min()), 3),
                    "negative_margins": int((m <= 0).sum()), "accuracy_pct": round(100 * acc, 2)})
    return out


def write(name, rows):
    with open(RES / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def main():
    from experiments.exp8_large_benchmark import catalogue, load
    t0 = time.time()
    from multiprocessing import Pool
    rows_a, rows_b, rows_d = [], [], []
    with Pool(2) as pool:
        for a, b, d in pool.imap(run_device_job, DEVICES):
            rows_a += a; rows_b += b; rows_d += d
    write("exp15_attestation_devices.csv", rows_a)
    write("exp15_attestation_summary.csv", summarise(rows_a))
    write("exp15_register_size.csv", rows_b)
    write("exp15_entropy_devices.csv", rows_d)
    write("exp15_distinctness.csv", distinctness(catalogue, load))
    json.dump({"devices": DEVICES, "shots": SHOTS, "photos": N_PHOTOS, "layers": LAYERS,
               "qubits_part_b": QUBITS, "photos_part_b": N_PHOTOS_B,
               "transpilation": "routing restricted to the best line of n qubits, optimisation level 1", "seconds": round(time.time() - t0),
               "note": "noise models of IBM devices (qiskit-ibm-runtime fake backends); not hardware"},
              open(RES / "exp15_run_info.json", "w"), indent=2)
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
