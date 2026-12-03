# DPF + Quantum Seal: tamper-destroying image provenance

[![CI](https://github.com/dpkrao91/dpf-quantum-seal/actions/workflows/ci.yml/badge.svg)](https://github.com/dpkrao91/dpf-quantum-seal/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

This repository holds the code, experiments, results and manuscript sources for the following manuscripts:

> **Quantum Seal: A Tamper-Destroying Capture System for Deepfake Prevention with Registry-Gated Keys and Image-Bound Quantum Circuits**
> Deepak Yadav\*, Nitu Yadav, Savita Sheoran
> (*International Journal of Intelligent Systems*, Wiley). Source: [`paper/ijis/`](paper/ijis/); the seal system (v1, v2) and its tamper evaluation, Experiments 6-14. An earlier version prepared for *Advanced Intelligent Systems* is in [`paper/aisy/`](paper/aisy/).

> **Image-bound quantum circuits and health-tested quantum randomness across noisy IBM processors for image provenance**
> Savita Sheoran, Deepak Yadav\*, Nitu Yadav
> (*npj Quantum Information*). Source: [`paper/npjqi/`](paper/npjqi/); the quantum study, Experiment 15: attestation on six IBM device models and four depths, predicted versus measured fidelity, register size (4-12 qubits), distinctness of ideal distributions, and entropy across devices.

> **Quantum Seal: Tamper-Destroying Image Provenance with Image-Bound Quantum Circuits and Post-Quantum Signatures**
> Nitu Yadav, Savita Sheoran, Deepak Yadav\*, Tabrej Khan, Mohammed Aman, Anton Satria Prabuwono
> (\*corresponding author; Springer Nature manuscript, 2026). Source: [`paper/qseal/`](paper/qseal/)

> **Implementation and Evaluation of a Multifaceted Deepfake Detection and Prevention Framework** (DPF)
> the same authors, manuscript under review, 2026. The code is in `src/` (v1.2.0 results unchanged).

## What the Quantum Seal does

Signed and registered provenance rejects a modified copy of an image, but the modified pixels stay usable. The Quantum Seal is a sealed distribution layer that makes **any modification destroy the image itself**:

1. The trusted capture device publishes the image through DPF (signature, watermark, registry).
2. It derives an **image-bound quantum circuit** (8 qubits, exact OpenQASM 2.0) from the SHA3 hash of the pixels.
3. It encrypts the pixels with ChaCha20 under a key from HKDF(OS randomness ‖ quantum randomness).
4. It packages the key with an **all-or-nothing transform**: the key is recoverable only from the exact, unmodified file.
5. It signs the container with the device key (Ed25519, Falcon-512 or ML-DSA through liboqs).

A viewer returns pixels only if six checks pass:
- the structure parses;
- the device is enrolled and not revoked;
- the signature verifies;
- the key-check value matches;
- the decrypted pixels rebuild the same circuit;
- the container is registered.

Otherwise it returns noise, wipes its buffer, can purge the file and raises an incident. A single flipped bit gives noise **even in a viewer that skips every check**.

What the quantum part is, honestly: the circuit is a verifiable binding descriptor that can be executed on IBM hardware, and the key can draw on quantum entropy. It is **not** a source of secrecy. A quantum *state* cannot be stored in an image file. See [`docs/QUANTUM_SEAL_FEASIBILITY.md`](docs/QUANTUM_SEAL_FEASIBILITY.md).

![Quantum Seal architecture](paper/qseal/figures/fig_architecture.png)

![One flipped bit destroys a sealed photo](paper/qseal/figures/fig_bitflip.png)

## Quick start

```bash
git clone https://github.com/dpkrao91/dpf-quantum-seal.git
cd dpf-quantum-seal
pip install -r requirements.txt
DPF_NO_CALIBRATION_DELAY=1 pytest -q            # 62 tests (2 timing checks skip with the flag)
python -m src.quantum_seal demo --out qseal_demo  # seal, tamper one bit, see the result
```

Command line:

```bash
python -m src.quantum_seal keygen camera.key --label "Camera A" --alg ed25519
python -m src.quantum_seal enroll camera.key trust.json
python -m src.quantum_seal seal photo.png photo.qsimg --key camera.key --qrng aer
python -m src.quantum_seal open photo.qsimg out.png --trust trust.json --purge
python -m src.quantum_seal circuit photo.qsimg      # print the embedded OpenQASM
```

Python:

```python
from src.quantum_seal import TrustedDevice, TrustStore, seal, open_seal, QiskitQRNG
dev = TrustedDevice.generate("camera", alg="ed25519")
trust = TrustStore(); trust.enroll(dev)
blob = seal(image_uint8_rgb, dev, {"title": "..."}, entropy=QiskitQRNG())
res = open_seal(blob, trust)          # res.intact, res.image, res.checks, res.reasons
```

Quantum entropy from real IBM hardware:

```python
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
backend = QiskitRuntimeService().least_busy(operational=True)
qrng = QiskitQRNG(sampler=SamplerV2(mode=backend), backend=backend)
```

## Results (release v1.3.0)

Every value is in a CSV file under `results/`.

| Result | Value | File |
|---|---|---|
| Untouched sealed photos opened as authentic (6 datasets) | 723 / 723 (95 % bound on false rejection 0.41 %) | `exp8_summary_by_dataset.csv` |
| Manipulated images accepted (11 edits × 3 attacker strategies) | 0 / 7,953 (bound 0.038 %) | `exp8_summary_by_dataset.csv` |
| Random single-bit flips that failed to destroy the image | 0 / 14,460 (bound 0.021 %) | `exp8_per_image.csv` |
| Naive decoder after one flipped bit, \|correlation\| with original | ≤ 0.0067 | `exp8_per_image.csv` |
| DPF learned detector on real photos | AUC 0.50 (TPR 36.5 % at FPR 36.4 %) | `exp8_summary_by_dataset.csv` |
| DPF provenance false rejections of untouched photos | 37 / 723 (5.1 %); 0 / 111 with the hash-first fix | `exp8_dpf_fix_check.json` |
| Quantum attestation accuracy, FakeBrisbane noise model, L = 1 / 2 / 4 layers | 99.93 / 98.48 / 91.01 % | `exp8_attestation.csv` |
| Seal / open time, median over 723 photos | 6.9 / 7.9 ms | `exp8_per_image.csv` |
| Container overhead | about 3.3 kB | `exp8_per_image.csv` |
| **Experiment D** – real deepfakes (FF++ c23 test, 5 methods; Celeb-DF v2 test): authentic frames rejected by the seal | 0 / 1,704 frames, 426 videos (bound 0.18 %) | `exp9_summary.csv` |
| Experiment D – real deepfake frames substituted into sealed originals and accepted (S1–S3) | 0 / 2,632 (bound 0.11 %); 0 / 658 four-frame segments | `exp9_summary.csv`, `exp9_per_method.csv` |
| Experiment D – DPF detector AUC, synthetic-trained / retrained on FF++ train | 0.47–0.55 / 0.52–0.59 in-dataset, 0.55 on Celeb-DF | `exp9_per_method.csv` |
| Experiment D – DPF provenance false rejections of authentic video frames | 512 / 1,704 (30.0 %; 516 in a first run); 0 with the hash-first fix | `exp9_summary.csv` |

The DPF v1.2.0 results (Experiments 1–5: signatures, watermark, payload, gas, synthetic detection) are unchanged and documented in `CHANGELOG.md` and `docs/`.

### Quantum Seal v2 prototype

`src/qseal2/` adds a registry-gated key share, chained stream sealing, a manufacturer certificate and secure-element counter, ML-DSA-65 / ML-KEM-768, a shallow attestation circuit and a derivative registry. See `docs/QSEAL2_PROTOTYPE.md`.

| Result (723 photographs, 11 manipulations, as in Experiment C) | Value | File |
|---|---|---|
| Authentic rejected / manipulated accepted / bit flips survived | 0 / 723, 0 / 7,953, 0 / 3,615 | `exp10_v2_summary.csv` |
| Re-encrypted forgeries (attacker knows the key) shown by a decoder that skips every check | 0 / 7,953 with the gate; 100 % for v1 and for four conventional constructions | `exp10_v2_summary.csv`, `exp10_ablation.csv` |
| Containers opened after revocation at the registry | 0 / 723 | `exp10_v2_summary.csv` |
| Chained streams (90 streams of 8 segments): later segments destroyed after one segment was flipped, replaced or dropped | 100 % (1,611 / 1,611); earlier segments intact | `exp10_stream_summary.csv` |
| Derivative registry at 64 bits: edited copies recognised (all 11 edits; 5 % crop) | 92.6 %; 21.9 % | `exp10_derivative_sweep.csv` |
| Shots for attestation of the 1-layer circuit (noise model, 100 photographs) | separable from 128 shots | `exp11_attestation_shots.csv` |
| Seal / open time, overhead (ML-DSA-65, certificate) | 12 / 10 ms, 18.5 kB | `exp10_v2_per_image.csv` |

Feasibility by size (`exp13_size_time`, one core, Python): Full-HD seals in 54 ms (v1), 70 ms (v2) or 43 ms (v2 single-pass); 8K in 1.0 to 1.7 s; the container adds a fixed 3.3 kB (v1) or 18.5 kB (v2). Quantum entropy (`exp14_quantum_entropy`): health-tested, conditioned qubit measurements feed the key and are recorded in the signed header; on simulators only so far.

Quantum devices (`exp15_quantum_devices`, noise models of IBM Brisbane, Sherbrooke, Kyiv, Torino, Fez and Marrakesh): with qubits chosen from calibration data, eight-qubit seal circuits separated 50 photographs from their one-pixel variants in all 1200 runs (one to four layers); predicted and measured (cross-entropy) fidelity agreed with correlation 0.94; margins held from 4 to 12 qubits; the entropy pipeline gave about 0.93 bit per raw bit and 43-44 shots per key on every device. Figures: `python experiments/fig_exp15.py`.

The FaceForensics++ / Celeb-DF version of these experiments is `experiments/exp12_v2_realfakes.py` (`notebooks/exp12_qseal2_colab.ipynb`); it has not been run on the real data yet.

**Is 100 % over-fitting?** No. The seal has no trained parameters (it compares hashes and verifies signatures), it was fixed before the benchmarks were used, it behaves identically on six independent datasets, and both error directions are measured. The learned detector, by contrast, *is* over-fitted to its synthetic training data. See `results/exp8_report.html`.

## Read these limits before using the numbers

1. **The seal proves integrity since sealing, not the truth of the scene.** A stolen device key or a dishonest enrolled device defeats it. Keep keys in a secure element and revoke compromised devices.
2. **Public seals are viewable by design.** An attacker can open one, edit it and re-encrypt it. A viewer that skips checks then shows the forgery; a compliant viewer rejects it (signature and circuit checks each fail). Use restricted mode to limit who can open a seal.
3. **Displayed pixels can be re-photographed** (the analog hole). No file format prevents this.
4. **The container is lossless.** Platform transcoding destroys it by design.
5. **DPF's post-quantum signatures are a calibrated stand-in** with correct sizes and **no security**. Use `DPF_USE_OQS=1` with liboqs-python, or Ed25519, for anything real.
6. **The attestation study uses a noise model**, not IBM hardware. Restricted mode uses X25519; ML-KEM is the post-quantum replacement.
7. **Two DPF issues found, not yet fixed in `src/`:** the watermark fails on odd image dimensions, and watermark-gated verification rejects 5.1 % of real photos. The fix is in `results/exp8_dpf_false_reject_diagnosis.json`.

## Reproducing the experiments

| Experiment | Command | Time (2 cores) | Output |
|---|---|---|---|
| DPF 1–5 | `python -m experiments.run_all` | ~5 min | `results/exp1..5_*` |
| A: controlled tamper matrix | `python -m experiments.exp6_quantum_seal` | ~1 min | `results/exp6_*` |
| B: Kodak-24 | `python -m experiments.exp7_kodak_benchmark && python -m experiments.exp7_report` | ~8 min | `results/exp7_*` |
| C: 723 photos, 6 datasets | `python -m experiments.exp8_large_benchmark --workers 2 && python -m experiments.exp8_report` | ~60 min | `results/exp8_*` |
| D: real deepfakes (FaceForensics++, Celeb-DF) | `python -m experiments.exp9_extract_frames ...` then `python -m experiments.exp9_real_deepfakes` | ~30 min after extraction | `results/exp9_*` |

### Experiment D: FaceForensics++ and Celeb-DF

Both datasets require the authors' permission and are not redistributed:
- **FaceForensics++:** request the download script at <https://github.com/ondyari/FaceForensics>, then run `download-FaceForensics.py <root> -d all -c c23 -t videos`.
- **Celeb-DF v2:** request it at <https://github.com/yuezunli/celeb-deepfakeforensics>.

```bash
# stage 1, where the videos are: aligned real/deepfake frames (test split) and face crops (train)
python -m experiments.exp9_extract_frames --ffpp /data/FF++ --celeb /data/Celeb-DF-v2 --out data/realfakes
# stage 2: seal, DPF provenance, video segments, bit flips, detector in- and cross-dataset
DPF_NO_CALIBRATION_DELAY=1 python -m experiments.exp9_real_deepfakes --cache data/realfakes --workers 2
```

The attacker replaces a sealed original frame with the *real* deepfake of the same frame (Deepfakes, Face2Face, FaceSwap, NeuralTextures, FaceShifter, Celeb-DF) under strategies S1–S3. The DPF detector is evaluated both as trained in the paper (synthetic data) and retrained on the official FF++ train split, then tested on FF++ test (in-dataset) and Celeb-DF (cross-dataset). `notebooks/exp9_ffpp_celebdf_colab.ipynb` runs both stages on Colab. Figures from the CSVs: `python -m experiments.exp9_report`.

The release results come from one Colab run (seed 2026, 4 frames per video, frames resized to a 384-pixel long side). FF++ Face2Face, FaceSwap and NeuralTextures were only partly downloaded (50, 71 and 50 of 140 test fakes); Deepfakes and FaceShifter are complete. The summary files are in `results/`; the per-frame files (`exp9_authentic.csv`, `exp9_substitutions.csv`, `exp9_segments.csv`, `exp9_detector_scores.csv`) are produced by the same run and are not committed.

Experiments B and C need the benchmark photos, which are not redistributed: run `bash scripts/download_benchmarks.sh` (all are public GitHub mirrors; see `data/bench/README.md`). Experiment C checkpoints each photo and resumes after an interruption.

Build the manuscript:

```bash
cd paper/qseal
pdflatex qseal_manuscript && bibtex qseal_manuscript && pdflatex qseal_manuscript && pdflatex qseal_manuscript
```

## Repository layout

```
dpf-quantum-seal/
├── src/
│   ├── quantum_seal/            # NEW: the Quantum Seal
│   │   ├── circuit.py           #   image-bound circuit, exact OpenQASM, state-vector simulator
│   │   ├── container.py         #   all-or-nothing container, seal / open / naive_decode / purge
│   │   ├── device.py            #   trusted devices, trust store, Ed25519 / DPF / liboqs signers
│   │   ├── entropy.py           #   OS, simulated, Qiskit (Aer or IBM) and hardware QRNG sources
│   │   ├── bridge.py            #   integration with the DPF pipeline, policy rule R5
│   │   └── __main__.py          #   command line
│   ├── qseal2/                  # v2 prototype: hardware root, registry gate, stream chain, derivative registry
│   ├── pipeline.py, crypto/, watermarking/, blockchain/, detection/, human_loop/, policy/   # DPF
├── experiments/                 # exp1-5 (DPF), exp6-8 (Quantum Seal), exp9 (FF++, Celeb-DF), exp10-14 (Seal v2, size/time, entropy), report builders
├── results/                     # CSV outputs, HTML reports, diagnosis JSON
├── tests/                       # 89 pytest tests (22 Quantum Seal v1, 17 v2, 10 design features, 4 Experiment D)
├── notebooks/                   # Colab notebook for Experiment D (FF++, Celeb-DF)
├── paper/
│   ├── ijis/                    # Quantum Seal manuscript (International Journal of Intelligent Systems)
│   ├── npjqi/                   # Quantum study manuscript, Experiment 15 (npj Quantum Information)
│   ├── aisy/                    # earlier version for Advanced Intelligent Systems
│   ├── dpf/                     # DPF manuscript + supplementary (Scientific Reports, rev. 1), TikZ figure sources
│   ├── qseal/                   # Quantum Seal manuscript (Springer Nature sn-jnl), bib, figures, TikZ sources
│   ├── dpf-addendum/            # Experiments 6-8 as a section for the DPF manuscript
│   └── figures/                 # generated experiment figures (PDF + PNG)
├── data/                        # synthetic generator; benchmark download notes
├── scripts/                     # benchmark downloader; FF++ subset downloader for Experiment D
└── docs/                        # feasibility analysis, architecture, reproducibility
```

## Citation

```bibtex
@misc{yadav2026qseal,
  title  = {Quantum Seal: A Tamper-Destroying Capture System for Deepfake Prevention with Registry-Gated Keys and Image-Bound Quantum Circuits},
  author = {Yadav, Deepak and Yadav, Nitu and Sheoran, Savita},
  note   = {Manuscript submitted to International Journal of Intelligent Systems, 2026. Code: https://github.com/dpkrao91/dpf-quantum-seal},
  year   = {2026}
}
```

GitHub also reads `CITATION.cff`.

## Licence and contact

MIT licence (see `LICENSE`). The Springer Nature class `paper/qseal/sn-jnl.cls` and its `.bst` file are distributed under their own terms (LPPL). Questions: open an issue, or write to Deepak Yadav (deepak.cse.rs@igu.ac.in), Nitu Yadav (nitu.cse.rs@igu.ac.in) or Savita Sheoran (savita.sheoran@igu.ac.in).
