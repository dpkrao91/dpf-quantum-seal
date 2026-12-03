"""Experiment 14 (L): quantum entropy for the sealing key.

Raw bits come from 8 qubits prepared with a Hadamard gate and measured. Six
sources are compared on 8 sequences of 2^20 raw bits each:

  os-csprng        operating-system generator (reference, not quantum)
  aer-ideal        noiseless simulator (pseudo-random; checks the pipeline)
  brisbane-model   simulator with the noise model of IBM's Brisbane processor
                   (readout error and relaxation bias the raw bits)
  stuck-qubit      Brisbane model, one qubit never receives its Hadamard gate
  biased-60/40     synthetic source, P(1) = 0.6
  sticky-0.8       synthetic source, each bit repeats the previous with p = 0.8

For each source: bias, min-entropy per raw bit (SP 800-90B most-common-value
and Markov estimates), health-test alarms, six SP 800-22 tests on the raw and
on the SHA3-conditioned bits, raw bits and shots needed per 256-bit sealing
key, and an estimate of processor time per key.

Part 2: a source that fails after start-up (drops to P(1) = 0.97): how many key
requests until the continuous tests raise an alarm, over 200 trials.

Part 3: 200 seals with the Brisbane-model source; the entropy label in the
signed header; all keys distinct.

Simulators are pseudo-random: this validates the pipeline and the effect of
device noise, not quantum randomness itself. Hardware runs are planned (WP5).

Out: results/exp14_entropy_sources.csv, exp14_entropy_nist.csv, exp14_run_info.json,
     paper/figures/fig23_entropy.*
Run: python -m experiments.exp14_quantum_entropy            (about 3 minutes)
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
N_BITS = 1 << 20
N_SEQ = 8                     # independent sequences per source for the SP 800-22 tests
REP_DELAY_S, JOB_OVERHEAD_S = 250e-6, 2.0


def main():
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime.fake_provider import FakeBrisbane

    from src.quantum_seal import qentropy as qe
    noisy = AerSimulator.from_backend(FakeBrisbane())
    sources = {
        "os-csprng": (qe.os_raw_source(), False),
        "aer-ideal": (qe.qiskit_raw_source(AerSimulator(), 8, seed=14), True),
        "brisbane-model": (qe.qiskit_raw_source(noisy, 8, seed=15), True),
        "stuck-qubit": (qe.qiskit_raw_source(noisy, 8, stuck=3, seed=16), True),
        "biased-60/40": (qe.biased_source(0.6, 17), False),
        "sticky-0.8": (qe.sticky_source(0.8, 18), False),
    }
    rows, nist, raw_keep = [], [], {}
    for name, (src, is_q) in sources.items():
        t0 = time.time()
        seqs = [src(N_BITS) for _ in range(N_SEQ)]
        bits = np.concatenate(seqs)
        a = qe.assess(bits, 8)
        h = 0.9 * a["h_min_per_bit"]
        hl = qe.health(bits, h)
        conds = [np.unpackbits(np.frombuffer(qe.condition(q, h, out_bits=10 ** 9), np.uint8)) for q in seqs]
        cond = np.concatenate(conds)
        prs, pcs = [qe.nist_tests(q) for q in seqs], [qe.nist_tests(c) for c in conds]
        pr = {t: min(p[t] for p in prs) for t in prs[0]}; pc = {t: min(p[t] for p in pcs) for t in pcs[0]}
        n_raw = sum(v >= 0.01 for p in prs for v in p.values())
        n_cond = sum(v >= 0.01 for p in pcs for v in p.values())
        per_key = math.ceil((256 + 64) / h)
        shots = math.ceil(per_key / 8)
        degraded = a["h_worst_qubit"] < 0.5
        rows.append({"source": name, "raw_bits": len(bits), "ones_fraction": round(a["ones_fraction"], 4),
                     "max_qubit_bias": round(a["qubit_bias_max"], 4),
                     "h_mcv_bit": round(a["h_mcv_bit"], 4), "h_markov_bit": round(a["h_markov_bit"], 4),
                     "h_mcv_byte_per_bit": round(a["h_mcv_byte_per_bit"], 4),
                     "h_worst_qubit": round(a["h_worst_qubit"], 4),
                     "h_min_per_bit": round(a["h_min_per_bit"], 4), "h_used_derated": round(h, 4),
                     "rct_alarms": hl["rct_alarms"], "apt_alarms": hl["apt_alarms"],
                     "flagged": int(degraded or h < 0.3 or hl["rct_alarms"] > 0 or hl["apt_alarms"] > 0),
                     "flag_reason": ("qubit below 0.5 bit" if degraded else "min-entropy below floor" if h < 0.3
                                     else "health alarm" if hl["rct_alarms"] or hl["apt_alarms"] else ""),
                     "nist_raw_passed_of_48": n_raw,
                     "conditioned_bits": len(cond),
                     "nist_conditioned_passed_of_48": n_cond,
                     "raw_bits_per_256bit_key": per_key, "shots_per_key_8_qubits": shots,
                     "est_qpu_s_per_key": round(JOB_OVERHEAD_S + shots * REP_DELAY_S, 3) if is_q else "",
                     "seconds": round(time.time() - t0, 1)})
        for t in pr:
            nist.append({"source": name, "test": t, "min_p_raw": round(pr[t], 4),
                         "raw_passed_of_8": sum(p[t] >= 0.01 for p in prs),
                         "min_p_conditioned": round(pc[t], 4),
                         "conditioned_passed_of_8": sum(p[t] >= 0.01 for p in pcs)})
        raw_keep[name] = bits[:8 * 20000].reshape(-1, 8).mean(axis=0)
        print({k: v for k, v in rows[-1].items() if k not in ("raw_bits",)}, flush=True)

    # ---- part 2: failure after start-up
    rng = np.random.default_rng(140)
    first_alarm = []
    for trial in range(200):
        state = {"n": 0}
        ok = qe.os_raw_source(); bad = qe.biased_source(0.97, int(rng.integers(1 << 30)))
        fail_at = 3

        def drift(n, state=state, ok=ok, bad=bad):
            state["n"] += 1
            return ok(n) if state["n"] <= fail_at else bad(n)
        q = qe.CertifiedQRNG(drift, "drift", startup_bits=32768)
        k = 0
        while q.healthy and k < 50:
            q.get_bytes(32); k += 1
        first_alarm.append(k - (fail_at - 1))        # requests served from the failed source before the alarm
    # false alarms of a healthy source
    q = qe.CertifiedQRNG(qe.os_raw_source(), "ok")
    for _ in range(20000):
        q.get_bytes(32)
    false_alarm = q.alarms

    # ---- part 3: seals keyed from the noisy quantum source
    from experiments.qseal2_core import world
    from src.qseal2 import open2, seal2
    from src.quantum_seal.container import parse
    W = world()
    src = qe.CertifiedQRNG(qe.qiskit_raw_source(noisy, 8, seed=99), "qiskit:brisbane-model", startup_bits=131072)
    img = np.random.default_rng(3).integers(0, 255, (64, 96, 3), dtype=np.uint8)
    t0 = time.time(); kcvs, labels, ok = set(), set(), 0
    for _ in range(200):
        b = seal2(img, W["se"], entropy=src)
        p = parse(b); kcvs.add(p.kcv); labels.add(p.header["entropy_source"])
        ok += int(open2(b, W["roots"]).intact)
    info = {"raw_bits_per_source": N_BITS * N_SEQ, "sequences_per_source": N_SEQ,
            "drift_trials": 200, "alarm_within_first_request_pct": round(100 * float(np.mean(np.array(first_alarm) <= 1)), 1),
            "max_requests_before_alarm": int(max(first_alarm)),
            "healthy_source_requests": 20000, "healthy_source_false_alarms": int(false_alarm),
            "seals_with_quantum_label": 200, "seals_opened": ok, "distinct_keys": len(kcvs),
            "header_label": sorted(labels)[0], "raw_bits_drawn_for_200_seals": src.raw_bits_used,
            "seconds_for_200_seals": round(time.time() - t0, 1),
            "note": "simulated sources are pseudo-random; hardware runs planned"}
    out = ROOT / "results"
    for fn, data in (("exp14_entropy_sources.csv", rows), ("exp14_entropy_nist.csv", nist)):
        with open(out / fn, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    (out / "exp14_run_info.json").write_text(json.dumps(info, indent=2))
    print(info)
    figure(rows, raw_keep)


def figure(rows, per_q):
    from experiments.exp7_kodak_benchmark import AQUA, BLUE, GREY, INK2, ORANGE, _style
    plt = _style()
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.9))
    names = [r["source"] for r in rows]
    y = np.arange(len(rows))
    axs[0].barh(y, [r["h_min_per_bit"] for r in rows], color=[ORANGE if r["flagged"] else AQUA for r in rows], height=0.6)
    axs[0].set_yticks(y, names, fontsize=7); axs[0].invert_yaxis(); axs[0].set_xlim(0, 1.02)
    axs[0].set_xlabel("Min-entropy per raw bit (orange: flagged by health checks)")
    axs[0].grid(axis="y", visible=False)
    for name, c in (("aer-ideal", GREY), ("brisbane-model", BLUE), ("stuck-qubit", ORANGE)):
        axs[1].plot(range(8), per_q[name], "o-", color=c, ms=3, lw=1.1, label=name)
    axs[1].axhline(0.5, color=INK2, lw=0.8, ls="--")
    axs[1].set_xlabel("Bit position within a shot"); axs[1].set_ylabel("Fraction of ones (first 20,000 shots)")
    axs[1].legend(fontsize=6.5)
    fig.tight_layout()
    fd = ROOT / "paper" / "figures"
    fig.savefig(fd / "fig23_entropy.pdf", bbox_inches="tight"); fig.savefig(fd / "fig23_entropy.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
