"""Figure: attestation margin by circuit depth (723 photographs, 4000 shots) and by
number of shots (one layer, 100 photographs). Reads results/exp8_attestation_raw.csv
and results/exp11_attestation_shots.csv; writes paper/figures/fig24_attestation_margins.pdf.

Margin of a photograph = TVD(counts, impostor fingerprint) - TVD(counts, genuine fingerprint).
A positive margin means the noisy counts are closer to the genuine circuit.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def main():
    raw = list(csv.DictReader(open(R / "exp8_attestation_raw.csv")))
    shots = list(csv.DictReader(open(R / "exp11_attestation_shots.csv")))
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.1, 1]})
    data = []
    for L in ("1", "2", "4"):
        data.append([float(r["tvd_impostor"]) - float(r["tvd_genuine"]) for r in raw if r["layers"] == L])
    bp = a.boxplot(data, widths=0.5, patch_artist=True, showfliers=True,
                   flierprops={"marker": ".", "markersize": 2, "markeredgecolor": "#555555"},
                   medianprops={"color": "black"})
    for p, c in zip(bp["boxes"], ("#2E7D5B", "#3A6EA5", "#B4561B")):
        p.set_facecolor(c); p.set_alpha(0.55)
    a.axhline(0, color="#A8322A", lw=0.8, ls="--")
    a.set_xticks([1, 2, 3], ["1 layer\n(26 CX)", "2 layers\n(58 CX)", "4 layers\n(125 CX)"])
    a.set_ylabel("Margin [TVD]")
    a.set_title("a) Circuit depth (723 photographs, 4000 shots)", loc="left", fontsize=8)
    for i, d in enumerate(data, start=1):
        neg = sum(x <= 0 for x in d)
        a.text(i, -0.105, f"{neg} of {len(d)} ≤ 0", ha="center", fontsize=7, color="#A8322A")
    a.set_ylim(-0.13, 0.82)
    n = [int(r["shots"]) for r in shots]
    b.plot(n, [float(r["mean_tvd_impostor"]) - float(r["mean_tvd_genuine"]) for r in shots],
           "o-", color="#3A6EA5", ms=3, label="mean margin")
    b.plot(n, [float(r["worst_margin"]) for r in shots], "s-", color="#B4561B", ms=3, label="worst margin")
    b.axhline(0, color="#A8322A", lw=0.8, ls="--")
    b.set_xscale("log", base=2)
    b.set_xlabel("Shots per attestation")
    b.set_ylabel("Margin [TVD]")
    b.set_title("b) Shots (one layer, 100 photographs)", loc="left", fontsize=8)
    b.legend(frameon=False, fontsize=7, loc="center right")
    for s in (a, b):
        s.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = ROOT / "paper" / "figures" / "fig24_attestation_margins.pdf"
    fig.savefig(out); print(out)


if __name__ == "__main__":
    main()
