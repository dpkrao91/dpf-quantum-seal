# Quantum Seal v2 prototype

`src/qseal2/` extends the v1 seal (`src/quantum_seal/`). v1 containers still open; every v2 option defaults to v1 behaviour.

## What v2 adds, and why

| Gap found in the v1 assessment | v2 mechanism | Code |
|---|---|---|
| A re-encrypted forgery (attacker S2, who knows the key of a public seal) is shown by a viewer that skips the signature check | **Registry gate**: the key package is `K xor M xor R`; the registry releases the share `R` only for a registered, unrevoked asset id, and registration needs a certified device signature | `registry.KeyGate`, `container.seal(gate=...)` |
| Destruction affects only the local copy | Revoking an asset or a device at the gate makes every copy undecodable | `KeyGate.revoke_asset`, `revoke_device` |
| One container per clip only | **Stream chain**: segment *i* is bound to a running hash of all earlier containers of its group, so tampering with one segment destroys the rest of the group; anchors every *N* segments limit the damage; a signed trailer fixes the length | `seal2.seal_stream`, `open_stream` |
| Every device key had to be enrolled; no hardware anchor | Manufacturer root -> device certificate in the signed header; secure-element contract with a monotonic capture counter; counter ledger detects a cloned key | `hardware.py` |
| Signatures were Ed25519 or a stand-in; restricted mode used X25519 | ML-DSA-65 (FIPS 204) and ML-KEM-768 (FIPS 203) from `cryptography` | `device.py` (`mldsa65`), `container.py` |
| The 4-layer circuit does not survive today's hardware noise | A separate 1-layer attestation circuit in the header, with a backend runner | `seal2.attest_on_backend` |
| An opened image can be exported, edited or re-photographed | Perceptual fingerprint in the signed header and in a derivative registry: a match means "derived from a sealed capture, not an original" | `registry.DerivativeRegistry` |

## Use

```python
from src.qseal2 import *
maker = Manufacturer(); se = SoftwareSE(); maker.provision(se)      # factory
roots = RootTrust(); roots.add_root(maker); gate = KeyGate()        # verifier side, registry
blob = seal2(image, se, {"title": "x"}, gate=gate, roots=roots)     # capture device
res = open2(blob, roots, gate=gate)                                 # res.intact, res.image
chain = seal_stream(frames, se, anchor_every=30)                    # video
```

## Experiments

| Script | Data | What it measures |
|---|---|---|
| `exp10_v2_photos` | the 723 photographs of Experiment C | ablation against conventional constructions; v2 seal matrix (11 manipulations x S1-S3, bit flips, revocation, cost); derivative registry; stream chain |
| `exp11_attestation_shots` | 100 of those photographs | shots needed for attestation on a noise model of IBM Brisbane |
| `exp12_v2_realfakes` | frame cache of Experiment D (FaceForensics++, Celeb-DF) | the same matrix with real deepfakes; notebook `notebooks/exp12_qseal2_colab.ipynb` |

Tests: `pytest tests/test_qseal2.py` (15 tests).

## Planned hardware mapping (not built yet)

| Contract in `hardware.SecureElement` | ATECC608B | TPM 2.0 (SLB 9672) | Android |
|---|---|---|---|
| non-exportable device key, `sign()` | `Sign` (ECDSA P-256) | `TPM2_Sign` | StrongBox Keymaster key |
| `next_counter()` | `Counter` command | NV counter (`TPM2_NV_Increment`) | rollback-protected storage |
| certificate | provisioned slot certificate | EK/AK certificate | key attestation chain |

These parts sign with ECDSA P-256, not ML-DSA. The hardware build therefore certifies an ML-DSA-65 key held in the trusted execution environment with the element's ECDSA key (hybrid chain).

## Limits

* The gate needs a network connection at open time and learns which asset is opened. Offline use falls back to the ungated v1 mode. A threshold of registries and an oblivious PRF are future work.
* A viewer written by the attacker can show anything; the gate protects viewers that follow the format, including careless ones.
* The stream chain trades loss tolerance for integrity: a lost segment makes the rest of its group undecodable. Choose `anchor_every` accordingly.
* The derivative registry only flags; it prevents nothing. A 5 % crop already defeats the simple fingerprint used here.
* `SoftwareSE` is an emulation. It gives no hardware protection.
* A compromised or dishonest capture device defeats any seal.
