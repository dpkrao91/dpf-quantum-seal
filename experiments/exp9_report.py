"""Experiment 9 (Experiment D) figures from the result CSVs alone.

    python -m experiments.exp9_report [--results results] [--fig-dir paper/figures]

fig17_real_deepfakes      per method: seal destroyed, DPF provenance caught,
                          detector AUC (synthetic-trained and FF++-trained)
fig19_detector_auc        detector AUC with 95 % bootstrap intervals over videos,
                          in-dataset (FF++ test) and cross-dataset (Celeb-DF)
fig18_cross_dataset_roc   ROC curves; only if exp9_detector_scores.csv is present
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read(p: Path):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def auc_plot(per_method, fig_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    from experiments.exp7_kodak_benchmark import BLUE, GREY, INK2, ORANGE, _style
    plt = _style()
    rows = list(reversed(per_method))
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    for i, p in enumerate(rows):
        for key, ci, c, dy in (("auc_synthetic_detector", "auc_synthetic_ci", GREY, -0.16),
                               ("auc_ffpp_trained_detector", "auc_ffpp_trained_ci",
                                ORANGE if p["dataset"] == "celebdf" else BLUE, 0.16)):
            if p[key] == "":
                continue
            v = float(p[key]); lo, hi = (float(x) for x in p[ci].split("-"))
            ax.errorbar(v, i + dy, xerr=[[v - lo], [hi - v]], fmt="o", color=c, ms=4,
                        capsize=2, lw=1.2)
    ax.axvline(0.5, color=INK2, lw=0.8, ls="--")
    ax.set_yticks(range(len(rows)),
                  [f"{'FF++' if p['dataset'] == 'ffpp' else 'Celeb-DF'} {p['method']}" for p in rows],
                  fontsize=7)
    ax.set_xlim(0.4, 1.005); ax.set_xlabel("AUC (95 % bootstrap interval over videos)")
    ax.axvline(1.0, color="#1baf7a", lw=2)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=GREY, marker="o", ls="", label="synthetic-trained"),
         Line2D([], [], color=BLUE, marker="o", ls="", label="FF++-trained, in-dataset"),
         Line2D([], [], color=ORANGE, marker="o", ls="", label="FF++-trained, cross-dataset"),
         Line2D([], [], color="#1baf7a", lw=2, label="Quantum seal (no threshold)")]
    ax.legend(handles=h, fontsize=6.5, loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.savefig(fig_dir / "fig19_detector_auc.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig19_detector_auc.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--fig-dir", type=Path, default=ROOT / "paper" / "figures")
    a = ap.parse_args(argv)
    a.fig_dir.mkdir(parents=True, exist_ok=True)
    from experiments.exp9_real_deepfakes import figures
    pm = _read(a.results / "exp9_per_method.csv")
    for p in pm:                                   # display name only
        if p["method"] == "CelebDF":
            p["method"] = "v2 synthesis"
    have_ff = any(p["auc_ffpp_trained_detector"] for p in pm)
    scores = a.results / "exp9_detector_scores.csv"
    F = []
    if scores.exists():
        F = [dict(r, score_ffpp_trained=float(r["score_ffpp_trained"]))
             for r in _read(scores) if r.get("score_ffpp_trained")]
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        figures(pm, F, have_ff, fig_dir=Path(td))
        for f in Path(td).iterdir():
            if f.name.startswith("fig17") or (F and f.name.startswith("fig18")):
                (a.fig_dir / f.name).write_bytes(f.read_bytes())
    auc_plot(pm, a.fig_dir)
    print("figures written to", a.fig_dir)


if __name__ == "__main__":
    main()
