"""Figures for Experiment 15 (devices, register size, distinctness, entropy).

Reads results/exp15_*.csv and writes
  paper/figures/fig25_devices.pdf        attestation across six device models
  paper/figures/fig26_register.pdf       register size
  paper/figures/fig27_distinct.pdf       distinctness of ideal distributions
  paper/figures/fig28_entropy_devices.pdf  raw-bit bias and min-entropy per device
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = ROOT / "paper" / "figures"
EAGLE = ["Brisbane", "Sherbrooke", "Kyiv"]
HERON = ["Torino", "Fez", "Marrakesh"]
COL = {"Brisbane": "#1F5A96", "Sherbrooke": "#3A8AC9", "Kyiv": "#8CB9E0",
       "Torino": "#B4561B", "Fez": "#E08A3C", "Marrakesh": "#F2C08A"}
MARK = {"Brisbane": "o", "Sherbrooke": "s", "Kyiv": "^", "Torino": "o", "Fez": "s", "Marrakesh": "^"}


def rd(name):
    return list(csv.DictReader(open(R / name)))


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)


def fig_devices():
    raw, summ = rd("exp15_attestation_devices.csv"), rd("exp15_attestation_summary.csv")
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for d in EAGLE + HERON:
        s = sorted([x for x in summ if x["device"] == d], key=lambda x: int(x["layers"]))
        L = [int(x["layers"]) for x in s]
        a.plot(L, [float(x["margin_median"]) for x in s], marker=MARK[d], color=COL[d], ms=3, lw=1, label=d)
    a.axhline(0, color="#A8322A", lw=0.7, ls="--")
    a.set_xticks([1, 2, 3, 4]); a.set_xlabel("Layers $L$"); a.set_ylabel("Median margin [TVD]")
    a.set_title("a", loc="left", fontweight="bold"); a.legend(frameon=False, fontsize=6, ncol=2)
    for d in EAGLE + HERON:
        r = [x for x in raw if x["device"] == d]
        b.scatter([float(x["fidelity_predicted"]) for x in r], [float(x["fidelity_xeb"]) for x in r],
                  s=3, color=COL[d], alpha=0.6, marker=MARK[d], lw=0)
    b.plot([0, 1], [0, 1], color="black", lw=0.7, ls=":")
    b.set_xlim(0, 1); b.set_ylim(0, 1.05)
    b.set_xlabel("Predicted fidelity"); b.set_ylabel("Measured fidelity (XEB)")
    b.set_title("b", loc="left", fontweight="bold")
    for d in EAGLE + HERON:
        r = [x for x in raw if x["device"] == d]
        c.scatter([float(x["fidelity_xeb"]) for x in r], [float(x["margin"]) for x in r],
                  s=3, color=COL[d], alpha=0.6, marker=MARK[d], lw=0)
    c.axhline(0, color="#A8322A", lw=0.7, ls="--")
    c.set_xlabel("Measured fidelity (XEB)"); c.set_ylabel("Margin [TVD]")
    c.set_title("c", loc="left", fontweight="bold")
    for s_ in (a, b, c):
        style(s_)
    fig.tight_layout(); fig.savefig(OUT / "fig25_devices.pdf")


def fig_register():
    r = rd("exp15_register_size.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.4))
    for d, col in (("Brisbane", COL["Brisbane"]), ("Torino", COL["Torino"])):
        ns = sorted({int(x["qubits"]) for x in r if x["device"] == d})
        med = [np.median([float(x["margin"]) for x in r if x["device"] == d and int(x["qubits"]) == n]) for n in ns]
        mn = [min(float(x["margin"]) for x in r if x["device"] == d and int(x["qubits"]) == n) for n in ns]
        f = [np.median([float(x["fidelity_xeb"]) for x in r if x["device"] == d and int(x["qubits"]) == n]) for n in ns]
        a.plot(ns, med, "o-", color=col, ms=3, label=f"{d}, median")
        a.plot(ns, mn, "s--", color=col, ms=3, label=f"{d}, worst")
        b.plot(ns, f, "o-", color=col, ms=3, label=d)
    a.axhline(0, color="#A8322A", lw=0.7, ls="--")
    a.set_xlabel("Qubits $n$ (one layer)"); a.set_ylabel("Margin [TVD]"); a.legend(frameon=False, fontsize=6)
    a.set_title("a", loc="left", fontweight="bold")
    b2 = b.twinx()
    ns = [4, 6, 8, 10, 12]
    b2.plot(ns, [2 ** n for n in ns], color="#777777", lw=0.8, ls=":")
    b2.set_yscale("log", base=2); b2.set_ylabel("Ideal outcomes $2^n$", color="#777777")
    b.set_xlabel("Qubits $n$ (one layer)"); b.set_ylabel("Measured fidelity (XEB)"); b.legend(frameon=False, fontsize=6)
    b.set_title("b", loc="left", fontweight="bold")
    style(a); b.spines["top"].set_visible(False); b2.spines["top"].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "fig26_register.pdf")


def fig_entropy():
    r = rd("exp15_entropy_devices.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.3))
    devs = [x["device"] for x in r]
    y = np.arange(len(devs))
    a.barh(y, [float(x["h_min_per_bit"]) for x in r], color=[COL[d] for d in devs], height=0.6)
    a.set_yticks(y, devs); a.invert_yaxis(); a.set_xlim(0.85, 1.0)
    a.set_xlabel("Min-entropy per raw bit"); a.set_title("a", loc="left", fontweight="bold")
    for i, x in enumerate(r):
        a.text(float(x["h_min_per_bit"]) + 0.003, i, f'{x["shots_per_key"]} shots/key', va="center", fontsize=6)
    for i, x in enumerate(r):
        b.plot([float(x["p1_min"]), float(x["p1_max"])], [i, i], color=COL[x["device"]], lw=3)
    b.axvline(0.5, color="black", lw=0.6, ls=":")
    b.set_yticks(y, devs); b.invert_yaxis()
    b.set_xlabel("Range of $P(1)$ over the eight qubits"); b.set_title("b", loc="left", fontweight="bold")
    style(a); style(b)
    fig.tight_layout(); fig.savefig(OUT / "fig28_entropy_devices.pdf")


def main():
    plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans"})
    fig_devices(); fig_register(); fig_entropy()
    print("figures written")


if __name__ == "__main__":
    main()
