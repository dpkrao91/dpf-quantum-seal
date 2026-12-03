# Reproducibility guide

This guide explains how each table and figure in the paper is produced from this repository.

## One command

```bash
pip install -r requirements-lock.txt
python -m experiments.run_all      # about 5 minutes on a 2-core machine
pytest                             # 36 tests
```

The reported run used a 2-core Intel Xeon virtual machine, Ubuntu 24.04.5 and CPython 3.13.18, with the package versions in `requirements-lock.txt`.

## What the tests check

`tests/test_reproducibility.py` re-runs each driver into a temporary folder and compares the output with the committed CSV:

* Experiments 3 and 4 (sizes and gas) depend only on byte counts and must match exactly.
* Experiments 2, 2b and 5 are seeded but use floating point, so they are compared within a small tolerance. Detector inference time is a wall-clock value and is not compared. The confusion matrix and score summary of Experiment 5 must match exactly.
* Experiment 1 is a timing measurement. The test checks the structure of the result and that post-quantum signing lands within 10 % of its calibration target. With `DPF_NO_CALIBRATION_DELAY=1` the timing check is skipped.

## Scripts, outputs and paper tables

| Script | Output in `results/` | Paper |
|---|---|---|
| `experiments/exp1_signature_perf.py` | `exp1_signature_perf.csv` | Table 4, Fig. 4; SI Tables S2, S10 |
| `experiments/exp2_watermark_quality.py` | `exp2_watermark_quality.csv` | Table 5, Fig. 5; SI Table S3 |
| `experiments/exp2b_jpeg_robustness.py` | `exp2_jpeg_robustness.csv` | Section 4.3; SI Table S4 |
| `experiments/exp3_resource_consumption.py` | `exp3_resource_consumption.csv` | Table 6, Fig. 6 |
| `experiments/exp4_gas_cost.py` | `exp4_gas_cost.csv` | Table 7, Fig. 7 |
| `experiments/evm_check/check.js` | `exp4_evm_check.csv`, `exp4_evm_check_proofs.txt` | Table 7 (EVM column); SI Table S5 |
| `experiments/exp5_detection_accuracy.py` | `exp5_detection_accuracy.csv`, `exp5_confusion_matrix.csv`, `exp5_score_summary.csv`, `exp5_feature_importance.csv` | Table 8, Figs. 8-9; SI Tables S6-S8 |

## Dataset seeds

All images are 512 x 512 RGB, made by `data/generate_synthetic.py`.

| Split | Generator | Seeds | Images |
|---|---|---|---|
| Training, authentic | `make_authentic` | 0-499 | 500 |
| Training, manipulated | `make_manipulated` | 10,000-10,499 | 500 |
| Test in-distribution, authentic | `make_authentic` | 1,000-1,199 | 200 |
| Test in-distribution, manipulated | `make_manipulated` | 11,000-11,199 | 200 |
| Test cross-distribution, authentic | `make_authentic` | 2,000-2,199 | 200 |
| Test cross-distribution, manipulated | `make_cross_dist` | 12,000-12,199 (second pass uses seed + 10,000) | 200 |
| Watermark hosts (Exp. 2, 2b) | `make_authentic` | 0-19 | 20 |
| Latency host (Exp. 1) | `make_authentic` | 42 | 1 |

The classifier uses `random_state=42` (80 trees, depth 3) and the simulated panel uses seed 42.

## Calibrated post-quantum timings

`src/crypto/dsa_wrapper.py` pads stand-in post-quantum calls to these targets (ms):

| Scheme | Sign | Verify |
|---|---|---|
| Dilithium-5 | 12.57 | 3.15 |
| Falcon-512 | 10.05 | 1.13 |
| SLH-DSA-128s | 1,450.79 | 3.11 |

They are inputs to the latency model, not measurements. To measure real signatures:

```bash
pip install liboqs-python
export DPF_USE_OQS=1
python -m experiments.exp1_signature_perf
```

Sizes are unchanged; timings become those of your machine.

## EVM cross-check (Experiment 4)

```bash
python -m experiments.evm_check.export_inputs
cd experiments/evm_check && npm install && node check.js
```

Versions used: Node.js 22, solc 0.8.20, Ganache 7.9.2 (Shanghai rules), ethers 6.13.4.

## Figures

The figures in the paper are drawn with TikZ/pgfplots from the CSV values. Their sources are in `paper/figures/src/`.
