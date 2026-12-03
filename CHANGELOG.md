# Changelog

## v1.5.1 (2026-12)

### Changed
- All manuscripts, package metadata and citation files list the three authors Nitu Yadav, Savita Sheoran and Deepak Yadav (Indira Gandhi University); contact e-mails are institutional.
- DPF manuscript: status "under consideration at Signal, Image and Video Processing"; author block and contributions updated.
- The Quantum Seal manuscript is the IJIS submission (`paper/ijis/`); the DPF citation in `paper/ijis` and `paper/npjqi` is updated.
- `exp7_report.py` and `exp8_report.py` write their LaTeX snippets to `results/`; CI builds `paper/ijis`.

### Removed
- `paper/aisy/` (earlier Advanced Intelligent Systems version), `paper/qseal/` (earlier Springer Nature version) and `paper/dpf-addendum/`.

## v1.5.0 (2026-12)

### Added
- Experiment 15 (`experiments/exp15_quantum_devices.py`, `results/exp15_*`, figures 25, 26, 28 via `experiments/fig_exp15.py`): attestation on six IBM device models, fidelity prediction, register size, distinctness, entropy across devices.
- `paper/ijis/`: manuscript for the International Journal of Intelligent Systems.
- `paper/npjqi/`: manuscript for npj Quantum Information (authors S. Sheoran, D. Yadav, N. Yadav), built on Experiment 15.
- `experiments/fig_attestation_margins.py` (figure 24).

## v1.4.0 (2026-11)

### Added
- `paper/aisy/`: manuscript and Supporting Information for *Advanced Intelligent Systems* (Wiley-VCH; authors D. Yadav, N. Yadav, S. Sheoran), set in the Wiley LaTeX template (`USG.cls`) following the journal checklist: American spelling, numbered references in square brackets in Chicago style (`make_refs.py`), units in square brackets in tables and axes, data and code availability with the repository link, Table of Contents text and 110 x 20 mm graphic. Covers the seal v1 and v2 and Experiments 6-14; new overview and container figures (TikZ sources in `paper/aisy/figures/src/`).
- Figures 14 and 22 redrawn with axis units in square brackets.

### Changed
- Version 1.4.0. Repository URL `github.com/dpkrao91/dpf-quantum-seal`.

### Changed
- A viewer that destroys an image now zeroises the buffer in one pass (was a per-byte Python loop).

### Added
- Experiment 13 (`exp13_size_time.py`, `results/exp13_*`, fig22): seal, open and destroy time, overhead and memory for ten image sizes from 128 x 128 to 8K, with a per-primitive breakdown.
- Single-pass mode (`single_pass=True`, header `ct_digest`): the ciphertext is hashed once and its digest is signed and masked. About 40 % faster at Full-HD and above; same results on the Kodak matrix (`results/exp13_single_pass_check.csv`).
- `src/quantum_seal/qentropy.py`: health-tested quantum entropy after SP 800-90B (start-up min-entropy assessment, repetition-count and adaptive-proportion tests, SHA3 conditioning, audit label in the signed header) and six SP 800-22 tests. Experiment 14 (`exp14_quantum_entropy.py`, `results/exp14_*`, fig23).
- `tests/test_features.py`: one test per design feature (effect with the feature, absence without it).
- Quantum Seal v2 prototype (`src/qseal2/`, `docs/QSEAL2_PROTOTYPE.md`): registry-gated key share with revocation (`KeyGate`), forward-chained stream sealing with anchors and a signed trailer, manufacturer certificate chain and secure-element contract with a capture counter (software emulation), counter ledger, perceptual-fingerprint derivative registry, shallow attestation circuit and backend runner. 15 tests.
- `src/quantum_seal`: optional external context bound into signature and mask, gate share, extra signed header fields, attestation circuit; `mldsa65` device signatures (FIPS 204) and ML-KEM-768 recipients (FIPS 203) through `cryptography`. v1 containers and all v1 tests are unchanged.
- Experiments 10-12: ablation against conventional constructions, v2 seal matrix, derivative registry and stream chain on the 723 photographs (`results/exp10_*`, fig20, fig21); shots for hardware attestation (`results/exp11_*`); the same matrix for the FaceForensics++ / Celeb-DF frame cache (`exp12`, Colab notebook; not yet run on the real data).
- Experiment D (`experiments/exp9_extract_frames.py`, `experiments/exp9_real_deepfakes.py`): Quantum Seal, DPF provenance and the DPF detector on FaceForensics++ (official splits in `experiments/ffpp_splits/`) and Celeb-DF v2. Real deepfake frames substituted into sealed originals under S1-S3, video-segment seals, bit flips, and the detector both as trained in the paper and retrained on FF++ train (in-dataset and cross-dataset AUC with bootstrap intervals). Colab notebook `notebooks/exp9_ffpp_celebdf_colab.ipynb`; 4 tests.
- Experiment D results (`results/exp9_summary.csv`, `exp9_per_method.csv`, `exp9_detector_fpr.csv`, `exp9_run_info.json`), `experiments/exp9_report.py`, figures fig17 and fig19. Seal: 0 false rejections in 1,704 authentic frames, 0 false acceptances in 2,632 deepfake substitutions, 0 missed in 8,520 bit flips. DPF Algorithm 1 rejected 30.0 % of authentic frames (30.3 % in a first run); hash-first check 0. Two independent runs with fresh keys gave identical seal results.
- Manuscript (`paper/qseal/`): new Section "Real deepfakes: FaceForensics++ and Celeb-DF", Tables 7-8, Figures 7-8; abstract, contributions, limitations and conclusion updated; four references added.

## v1.3.0 (2026-11) - Quantum Seal

Companion release of the manuscript *Quantum Seal: Tamper-Destroying Image Provenance with Image-Bound Quantum Circuits and Post-Quantum Signatures* (`paper/qseal/`). All DPF v1.2.0 results are unchanged.

### Added
- `paper/qseal/`: Springer Nature (sn-jnl) manuscript, bibliography, figures and TikZ sources.
- `.github/workflows/ci.yml`, `scripts/download_benchmarks.sh`.
- `src/quantum_seal/`: image-bound quantum seal circuit (OpenQASM 2.0, built-in simulator matching Qiskit), all-or-nothing self-destructing container (`.qsimg`), trusted-device identities and trust store, restricted (recipient-only) mode, fail-closed opener with optional on-disk purge, quantum entropy sources (Qiskit SamplerV2, hardware QRNG), CLI (`python -m src.quantum_seal`).
- `src/quantum_seal/bridge.py`: integration with `Pipeline.publish/verify`, container-hash registration, policy rule `R5-qseal-destroyed`.
- `experiments/exp6_quantum_seal.py` and `results/exp6_*.csv`: tamper matrix and overhead.
- `tests/test_quantum_seal.py`: 22 tests.
- `docs/QUANTUM_SEAL_FEASIBILITY.md`: feasibility analysis, operating plan, roadmap.
- `experiments/exp7_kodak_benchmark.py`, `experiments/exp7_report.py`: Kodak-24 benchmark (11 manipulations, 3 defences, 3 attacker strategies, noisy-hardware attestation); `results/exp7_*.csv`, `results/exp7_report.html`, figures fig10-fig13, `paper/dpf-addendum/exp7_section.tex`.
- `experiments/exp8_large_benchmark.py`, `experiments/exp8_report.py`: 723 photos from 6 public datasets (Kodak, BSDS500, Urban100, Sun-Hays80, Set14, Set5), false-rejection and false-acceptance rates with 95 % bounds, 14,460 random bit flips, attestation at scale; `results/exp8_*`, figures fig14-fig16, `paper/dpf-addendum/` (results section, bib63-bib75, `apply_exp7_8.py`).

### Found (not yet fixed in src/)
- `watermarking.embed` fails on odd image dimensions (broadcast error); Experiment 8 crops one row/column.
- `Pipeline.verify` rejects 5.1 % of untouched real photos (37/723) because the watermark does not read back bit-exactly and Algorithm 1 requires the extracted signature to match. Verifying the record found by asset hash and treating the embedded signature as optional removed all 111 false rejections in a re-test with 0/407 false acceptances (`results/exp8_dpf_fix_check.json`).

## v1.2.0 (2026-11) - revision for the journal

Results changed in this release. All numbers in the revised paper come from this version.

### Fixed
- Verification could never succeed: the signed hash was taken before watermarking and checked after it. The pipeline now signs the content hash and also registers the hash of the published file (`contentOf` mapping, `lookup_asset`). A one-pixel or one-field change now breaks provenance and raises rule R1.
- Experiment drivers wrote fixed values. All drivers now measure; `use_canonical` defaults to `False`.
- The gas model used pre-Berlin prices and all-zero signatures. It now uses EIP-2929 (22,100 gas per new slot, 5,000 per update) and EIP-2028 calldata prices, ABI encoding, Solidity storage layout and realistic signature bytes.
- The Python Merkle tree used SHA3-256 while the contract used Keccak-256. Both now use Keccak-256 with sorted pairs.
- `MediaRegistry.sol` rewritten to match the model (`registerMedia`, `setStatus`, `lookupAsset`, `publishBatch`, `verifyInclusion`). It compiles with solc 0.8.20. It has no access control.
- Watermark docstrings said "green channel"; the code embeds in luminance.
- `pyproject.toml` dependencies and URLs corrected; `pycryptodome` added.

### Added
- Calibrated post-quantum stand-in: seed-derived keys, HMAC-SHA3-512, time padding to `CALIBRATED_MS` (disable with `DPF_NO_CALIBRATION_DELAY=1`).
- `exp2b_jpeg_robustness.py`: the watermark does not survive JPEG, even at quality 95.
- Experiment 5 now writes the confusion matrix, score summary and feature importance.
- `experiments/evm_check/`: replays Experiment 4 on Ganache; the model is 0.48-2.61 % below the EVM.
- Tests: post-quantum round trip and tamper, calibration timing, pipeline provenance, Merkle proofs, reproducibility of every CSV (36 tests).
- `requirements-lock.txt`, CI workflow, LaTeX sources of the paper in `paper/`.

### Changed
- Authors: Nitu Yadav, Savita Sheoran and Deepak Yadav. Corresponding authors: Nitu Yadav and Deepak Yadav.
- Title of the paper: "Implementation and Evaluation of a Multifaceted Deepfake Detection and Prevention Framework".

## v1.0.0 (2026) - first submission
