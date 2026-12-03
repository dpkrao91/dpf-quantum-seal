# Architecture

This document maps the four modules of the framework to the source files in this repository.

```
┌──────────────────────────────────────────────────────────────┐
│                      src/pipeline.py                          │
│   Scenario A (publish) and Scenario B (verify)    │
└─────┬──────────────┬──────────────┬──────────────┬───────────┘
      │              │              │              │
      ▼              ▼              ▼              ▼
┌───────────┐ ┌─────────────┐ ┌───────────┐ ┌──────────────┐
│ M1: Trust │ │M2: Detection│ │M3: Human  │ │M4: Policy &  │
│ Assurance │ │& Monitoring │ │in the Loop│ │Governance    │
└───────────┘ └─────────────┘ └───────────┘ └──────────────┘
      │              │              │              │
      │              │              │              │
src/crypto/    src/detection/  src/human_loop/  src/policy/
src/watermarking/                                    
src/blockchain/                                      
```

## Module 1 — Trusted Content Assurance

Three files cooperate:

| File | Role |
|---|---|
| `src/crypto/dsa_wrapper.py` | Real RSA and ECDSA; calibrated stand-in for Dilithium-5, Falcon-512 and SLH-DSA-128s with NIST round-3 sizes. `DPF_USE_OQS=1` switches to liboqs. |
| `src/watermarking/dwt_svd_hybrid.py` | Hybrid DWT + SVD + QIM embedder/extractor; embeds (DPF1 header + signature + metadata) into the LH and HL Haar sub-bands of the luminance channel, with the QIM step scaled by each sub-band's largest singular value. |
| `src/blockchain/blockchain_sim.py` | Gas-accurate Ethereum simulator. Prices per-item registration and Merkle-batched registration with current gas rules; Merkle trees use Keccak-256 with sorted pairs, as the contract does. |
| `src/blockchain/MediaRegistry.sol` | The Solidity contract that the model prices. `experiments/evm_check/` replays the calls on Ganache; the model is within 2.61 % of the EVM. The contract has no access control. |

## Module 2 — Detection and Monitoring

One file, `src/detection/detector.py`. Extracts 14 hand-crafted features per image (Laplacian energy, FFT spectral slope, JPEG-grid variance, GAN-grid signature, colour residuals, etc.) and trains a gradient-boosted decision tree.

A real production deployment should replace this with an Xception checkpoint exported via ONNX; the `predict_proba` API is intentionally identical so the swap is one line.

## Module 3 — Awareness, Training, and Human-in-the-Loop

`src/human_loop/panel.py`. A simulated 10-expert Likert panel with per-reviewer accuracy drawn from `N(0.90, 0.05)` clipped to `[0.60, 0.99]`. Verdict aggregation uses the 75 %-threshold rule of Alkhatib (2025).

## Module 4 — Policy, Governance, and Regulation

`src/policy/engine.py`. A rule engine that evaluates pipeline events against user-defined predicates and emits typed incidents (`Info` / `Warning` / `Critical`) routed to operations, human reviewers, takedown teams, and law enforcement.

Includes a JSONL audit trail (one line per incident) compatible with any SIEM.

## Data flow (Scenario A — publish)

```
image + metadata
     │
     ▼
sha3-256(image || metadata)  ── media_id ──────────────────┐
     │                                                      │
     ▼                                                      │
sign(sk, media_id) ── signature ──┐                        │
     │                             │                        │
     │                             ▼                        │
     │                pack_payload(sig, meta) ── payload    │
     │                             │                        │
     ▼                             ▼                        ▼
extract_features() ──── score    embed() ── watermarked    register_media()
     │                  (0.6+)                                      │
     │                rejected                                       ▼
     │                  by M4                                  GasReceipt
     ▼                                                              │
policy.evaluate() ◀─────────────────────────────────────────────────┘
```

## Data flow (Scenario B — verify)

```
received image J + metadata M
     │
     ├── a = sha3-256(J || M)          (asset hash of the received file)
     ├── extract(J) ── embedded signature σ' (or none)
     │
     ▼
record = lookup_asset(a)
record found, σ' == record.σ and verify(pk, record.h, σ')?
     │ yes                                   │ no
     ▼                                       ▼
verdict = authentic                  score = detector(J)
(provenance confirmed)                       │
                                  0.4 ≤ score ≤ 0.6 ── yes ── panel verdict
                                             │ no
                                             ▼
                                  authentic if score < 0.5 else fake
     │                                       │
     └──────────────► policy.evaluate() ◄────┘
                      R1: signature present but invalid  -> critical (ops, law enforcement)
                      R2: score > 0.6                    -> critical (ops, takedown)
                      R3: score in [0.4, 0.6]            -> warning (human review)
                      R4: publish succeeded              -> info (ops)
```

## Why "calibrated" PQ wrapper

A production deployment of the framework MUST use real liboqs for the PQ schemes; the calibrated wrapper inside this repository:

1. Reproduces the NIST round-3 key and signature sizes exactly, so payload, watermark, and gas-cost experiments are bit-exact.
2. Pads each call to a fixed time target (see `CALIBRATED_MS`). These targets are inputs, not measurements.
3. Has no security. It uses HMAC-SHA3-512, and the public key carries the secret seed.

Setting the environment variable `DPF_USE_OQS=1` routes signing and verification through liboqs and recovers the genuine PQ hardness assumptions. Every other component is unchanged.

## Gas model

The gas experiments run offline with a deterministic model that needs no Ethereum node. `src/blockchain/blockchain_sim.py` implements:

| Constant | Value | Source |
|---|---|---|
| `G_TRANSACTION` | 21 000 | base transaction cost |
| `G_CALLDATA_ZERO` | 4 | per-byte zero calldata (EIP-2028) |
| `G_CALLDATA_NONZERO` | 16 | per-byte non-zero calldata (EIP-2028) |
| `G_SSTORE_NEW` | 22 100 | fresh storage slot: 20 000 + 2 100 cold access (EIP-2929) |
| `G_SSTORE_UPDATE` | 5 000 | update of an existing slot: 2 900 + 2 100 cold access |
| `G_LOG_BASE` | 375 | per LOG opcode |
| `G_LOG_TOPIC` | 375 | per indexed topic |
| `G_LOG_BYTE` | 8 | per byte of non-topic LOG data |

Calldata is ABI-encoded, and storage follows Solidity's layout (a `bytes` field takes one length slot plus one slot per 32 bytes).
