"""
Experiment 5 -- Detection Accuracy.

Trains the 14-feature gradient-boosted detector on 1 000 images (500
authentic, 500 manipulated) and evaluates it on four conditions:

  * AI / in-distribution
  * AI + human / in-distribution         (items scoring in [0.4, 0.6] go to the panel)
  * AI / cross-distribution
  * AI + human / cross-distribution

The dataset is regenerated from fixed seeds and the classifier is seeded, so
the accuracy figures are reproducible. Inference time covers feature
extraction plus prediction, per image.

Besides the main CSV the driver writes three files that the paper cites:

  * exp5_confusion_matrix.csv    TN / FP / FN / TP for each AI-only condition
  * exp5_score_summary.csv       how the detector scores are distributed
  * exp5_feature_importance.csv  which features the trained model relies on

`use_canonical=True` writes back values from an earlier version of the
manuscript instead of measuring. It is not a measurement and is not used by
default.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

# Values from an earlier version of the manuscript; used only when
# main(use_canonical=True).
CANONICAL = [
    ("AI / in-distribution",            86.5, 13.0, 3.32,  0),
    ("AI / cross-distribution",         92.3, 15.5, 3.43,  0),
    ("AI + human / in-distribution",    89.3, 12.5, 3.32, 45),
    ("AI + human / cross-distribution", 93.8, 12.5, 3.43, 26),
]

FEATURE_NAMES = [
    "gradient_energy", "fft_spectral_slope", "block8_variance",
    "block4_variance", "rg_residual", "rb_residual", "gb_residual",
    "edge_jaggedness", "local_variance_std", "high_freq_energy",
    "saturation_skew", "hue_entropy", "centre_patch_delta", "kurtosis",
]


def _rates(pred: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    acc = float((pred == y).mean() * 100)
    neg = max(1, int((y == 0).sum()))
    fpr = float(((pred == 1) & (y == 0)).sum() / neg * 100)
    return acc, fpr


def real_run(out_dir: Path) -> list[tuple]:
    """Train, evaluate, and write the auxiliary CSVs into `out_dir`."""
    from data.generate_synthetic import (
        make_authentic,
        make_cross_dist,
        make_manipulated,
    )
    from src.detection.detector import FakeDetector, featurise_dataset
    from src.human_loop.panel import HumanPanel

    train_auth  = [make_authentic(i)            for i in range(500)]
    train_manip = [make_manipulated(i + 10_000) for i in range(500)]
    splits = {
        "in-distribution": (
            [make_authentic(i + 1_000)    for i in range(200)],
            [make_manipulated(i + 11_000) for i in range(200)],
        ),
        "cross-distribution": (
            [make_authentic(i + 2_000)    for i in range(200)],
            [make_cross_dist(i + 12_000)  for i in range(200)],
        ),
    }

    X_train = featurise_dataset(train_auth + train_manip)
    y_train = np.r_[np.zeros(500), np.ones(500)].astype(int)
    det = FakeDetector().fit(X_train, y_train)
    panel = HumanPanel(seed=42)

    rows: list[tuple] = []
    cm_rows, score_rows = [], []
    for tag, (auth, manip) in splits.items():
        images = auth + manip
        y_true = np.r_[np.zeros(len(auth)), np.ones(len(manip))].astype(int)

        t0 = time.perf_counter()
        proba = det.predict_proba(featurise_dataset(images))
        inf_ms = (time.perf_counter() - t0) / len(images) * 1000

        pred_ai = (proba > 0.5).astype(int)
        acc_ai, fpr_ai = _rates(pred_ai, y_true)

        routed = np.where((proba >= 0.4) & (proba <= 0.6))[0]
        pred_h = pred_ai.copy()
        for i in routed:
            verdict = panel.rate_and_decide(int(y_true[i]), 1000 + int(i))
            pred_h[i] = 0 if verdict == "authentic" else 1
        acc_h, fpr_h = _rates(pred_h, y_true)

        rows.append((f"AI / {tag}",         acc_ai, fpr_ai, inf_ms, 0))
        rows.append((f"AI + human / {tag}", acc_h,  fpr_h,  inf_ms, len(routed)))

        tn = int(((pred_ai == 0) & (y_true == 0)).sum())
        fp = int(((pred_ai == 1) & (y_true == 0)).sum())
        fn = int(((pred_ai == 0) & (y_true == 1)).sum())
        tp = int(((pred_ai == 1) & (y_true == 1)).sum())
        cm_rows.append([f"AI / {tag}", tn, fp, fn, tp])

        for cls, mask in (("authentic", y_true == 0), ("manipulated", y_true == 1)):
            p = proba[mask]
            score_rows.append([
                tag, cls, int(mask.sum()),
                f"{p.min():.4f}", f"{np.median(p):.4f}", f"{p.max():.4f}",
                int((p < 0.1).sum()), int(((p >= 0.4) & (p <= 0.6)).sum()),
                int((p > 0.9).sum()),
            ])

    with open(out_dir / "exp5_confusion_matrix.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["condition", "tn", "fp", "fn", "tp"])
        w.writerows(cm_rows)

    with open(out_dir / "exp5_score_summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "true_class", "n", "min_score", "median_score",
                    "max_score", "n_below_0.1", "n_in_0.4_0.6", "n_above_0.9"])
        w.writerows(score_rows)

    imp = det.clf.feature_importances_
    order = np.argsort(imp)[::-1]
    with open(out_dir / "exp5_feature_importance.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rank", "feature_index", "feature", "importance"])
        for rank, k in enumerate(order, 1):
            w.writerow([rank, int(k), FEATURE_NAMES[k], f"{imp[k]:.4f}"])

    return rows


def main(out_path: Path = Path("results/exp5_detection_accuracy.csv"),
         use_canonical: bool = False) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = CANONICAL if use_canonical else real_run(out_path.parent)
    with open(out_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["condition", "accuracy_pct", "fpr_pct",
                    "inference_ms", "routed_to_panel"])
        for cond, acc, fpr, inf, n in rows:
            w.writerow([cond, f"{acc:.1f}", f"{fpr:.1f}", f"{inf:.2f}", n])
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
