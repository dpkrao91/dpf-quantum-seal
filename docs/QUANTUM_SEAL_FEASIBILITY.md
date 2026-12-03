# Quantum Seal for DPF: Feasibility, Operating Plan and Implementation

*Prepared for the DPF framework (repository v1.2.0). Date: 4 November 2026.*

## 1. The request and the short answer

**Request.** A trusted device that captures a picture adds a quantum circuit to it as part of the image. If anyone modifies the picture or tampers with it in any way (for example, to make a deepfake), the picture is destroyed completely.

**Short answer.** Part of this can be built and tested now, part of it is physically impossible, and part of it is research for later.

| Element of the request | Feasible? | Why |
|---|---|---|
| Put a quantum circuit inside the image file | **Yes, now** | A circuit is a description (OpenQASM text), and text can sit in a file header. It can be bound to the exact pixels. |
| Put a *quantum state* inside the image so that physics enforces the seal | **No** | Quantum states cannot be written to classical files, JPEG/PNG or disks. They live in quantum hardware and lose coherence within microseconds to, at best, hours in laboratory systems. Nobody can send them to consumers over the internet. |
| Make any modification destroy the picture completely | **Yes, within the sealed file** | Use authenticated, all-or-nothing encryption: changing one bit of the file makes the whole picture unrecoverable from that file, even in a viewer that ignores every check. *Implemented and measured below.* |
| Make the file "destroy itself" on someone else's computer | **Partially** | A file is passive data and cannot run anything on its own. Compliant viewers fail closed: they show noise, wipe the decrypted buffer and can overwrite the local copy. An attacker's own tools do not have to do that. But they still cannot recover the picture from a tampered file. |
| Stop a deepfake made from the picture once it is displayed | **No (for any technology)** | Once correct pixels are on a screen they can be screenshotted or re-photographed (the "analog hole"). Mitigation: the DPF watermark and registry still apply to the opened pixels, and *restricted mode* limits who can open the picture at all. |
| Unforgeable "quantum images" based on the no-cloning theorem (quantum money / quantum tokens) | **Research, roughly TRL 1–3** | This needs quantum memory at every holder of the image. It is not deployable in this decade for consumer media. |

So the defensible contribution is a **quantum-bound, self-destructing image container**:
- The capture device seals the picture.
- An image-specific quantum circuit (QSC) is embedded and cryptographically bound to the pixels.
- Quantum hardware can supply the key entropy.
- Any modification destroys the picture.

The protection comes from SHA3, ChaCha20 and the device's post-quantum signature. The quantum part provides binding, entropy and hardware attestation. **It does not provide secrecy, and the paper should not claim it does.**

## 2. Fit with the submitted paper

The manuscript defines three capabilities:
- **Detection.**
- **Registration-side (provenance) prevention:** a changed copy is not accepted as the registered original.
- **Proactive (generator-side) prevention,** which it explicitly does not implement.

QSeal strengthens the second capability and moves it one step towards the third:

- **Today (v1.2.0):** a changed copy *fails verification*, but its pixels remain fully usable.
- **With QSeal:** a changed sealed copy *has no usable pixels at all*. A party who wants to edit must first open a legitimate seal, and the edited result can never verify as the trusted device's capture.
- **Restricted mode:** in addition, only named recipients (for example, a newsroom) can open the picture, so generators cannot take source material from distributed copies.

It fills two items in the paper's limitations section:
- a fragile, tamper-destroying layer to complement the watermark, which does not survive JPEG;
- a concrete device-side capture path.

## 3. Design (as implemented in `src/quantum_seal/`)

### 3.1 Sealing on the trusted device

```
d    = SHA3-256(pixels)
QSC  = circuit with angles from SHA3-512(nonce || d || device_id)   # 8 qubits, 4 layers
K    = HKDF-SHA3( os_random(32) || quantum_entropy(32) )             # QRNG optional
C    = ChaCha20_K(pixels)
hdr  = {shape, nonce, device_id, sig_alg, OpenQASM(QSC), SHA3(QASM),
        top-16 output probabilities of QSC, entropy source, metadata}
KCV  = SHA3("kcv" || K)[:16]
sig  = Sign_device( SHA3-512(hdr || C || KCV) )                       # Falcon-512 / ML-DSA
M    = SHA3-256(hdr || C || KCV || sig)                               # all-or-nothing mask
T    = K xor M  [xor X25519/ML-KEM wrap per recipient in restricted mode]
file = MAGIC | hdr | C | KCV | sig | T
```

### 3.2 Opening (fail-closed)

The viewer returns the exact pixels only if **all** of these pass:
1. The structure parses.
2. The device is enrolled in the trust store and not revoked.
3. The device signature verifies.
4. The key recovered from the AONT package matches the signed KCV.
5. The decrypted pixels rebuild the *same* quantum circuit and fingerprint.
6. The container's hash is in the DPF registry (when a registry is attached).

Otherwise it returns noise and zeroises the decrypted buffer. On request it also overwrites the file, renames it `*.destroyed` and writes a tombstone JSON. In the DPF bridge it also raises a CRITICAL incident, `R5-qseal-destroyed`, routed to ops, takedown and law enforcement.

### 3.3 Why the destruction is complete

The key is recoverable only as `K = T xor SHA3(every other byte of the file)`.

- Flipping any bit of the header, ciphertext, KCV or signature gives an unrelated `M`, hence an unrelated `K`.
- Flipping a bit of `T` changes `K` directly.

In both cases ChaCha20 under the wrong key turns every pixel into uniform noise. This is Rivest's all-or-nothing package transform. It needs no cooperation from the viewer.

### 3.4 Role of the quantum circuit

- **Binding descriptor.** The circuit is a deterministic function of the pixels, so the decoded content is checked twice: by the signature and by circuit reconstruction.
- **Portable and exact.** Angles lie on a 2π/65536 grid, so the QASM text is the same on every platform. The built-in simulator matches Qiskit's `Statevector` to about 1e-16 (tested).
- **Hardware attestation (Phase 4).** The same QASM can run on IBM Quantum. The ideal fingerprint can then be compared with hardware shot statistics using a total-variation-distance threshold, because real devices are noisy.
- **Quantum entropy.** `QiskitQRNG` takes randomness from any Qiskit SamplerV2. `HardwareQRNG` reads a device QRNG chip. Commercial QRNG chips already ship in some phones, such as the Samsung Galaxy Quantum series with ID Quantique chips. The OS CSPRNG is always mixed in, so a weak QRNG cannot weaken the key.

## 4. Results (Experiment 6, `experiments/exp6_quantum_seal.py`)

The test set is five 512×512 synthetic hosts from the paper's generator. Random single-bit flips use 200 trials per region.

**Tamper matrix** (`results/exp6_tamper_matrix.csv`)

| Attack | Trials | Destroyed by QSeal viewer | Naive decoder: mean abs. correlation with original | Naive decoder PSNR (dB) |
|---|---:|---:|---:|---:|
| 1-bit flip in header | 200 | 100 % | 0.0006 | 6.98 |
| 1-bit flip in ciphertext | 200 | 100 % | 0.0009 | 10.11 |
| 1-bit flip in key package T | 200 | 100 % | 0.0008 | 10.11 |
| 1-bit flip in KCV | 200 | 100 % | 0.0009 | 10.11 |
| 1-bit flip in signature | 200 | 100 % | 0.0010 | 10.11 |
| Ciphertext spliced from another seal | 5 | 100 % | 0.0010 | 10.11 |
| Truncation (64 bytes) | 5 | 100 % | unparsable | – |
| Pixel edit, re-sealed with an untrusted key | 5 | 100 % | 0.966 (attacker's own image) | 30.28 |
| No tamper (control) | 5 | 0 % | 1.000 (bit-exact) | ∞ |

A naive decoder of a tampered file produces noise (correlation ≈ 0; about 10 dB is the PSNR of uniform noise against these hosts; header flips sometimes break the JSON first). The re-seal row is the honest limit: an attacker can publish an edited picture under *their own* key. It is never accepted as the trusted device's capture.

**Overhead** (`results/exp6_overhead.csv`, 512×512×3, medians of 15 runs)

| Signature | Entropy source | Overhead (bytes) | Seal (ms) | Open (ms) |
|---|---|---:|---:|---:|
| Ed25519 | OS CSPRNG | 3,263 | 9.7 | 11.5 |
| Ed25519 | simulated QRNG | 3,263 | 10.2 | 12.1 |
| Falcon-512 (DPF stand-in, delay off) | OS CSPRNG | 3,875 | 9.7* | 11.7* |
| Ed25519 | Qiskit Aer sampler | 3,279 | 20.5 | 11.5 |

\*Run with `DPF_NO_CALIBRATION_DELAY=1`. Add the paper's calibrated 10.05 ms sign and 1.13 ms verify for Falcon-512. The overhead is about 0.4 % of the raw image. Most of it is the OpenQASM text (about 2.4 kB), which could be compressed or replaced by its hash plus the seed if needed.

### 4b. Benchmark on real photographs (Experiment 7, Kodak-24)

Setup: 24 lossless Kodak photos × 11 manipulations, including real face swaps on the 3 photos with confirmed faces, Poisson splices, copy-move, inpainting, colour grading, JPEG Q90, resampling, noise, crop and a single ±1 pixel change. That gives 264 manipulated images per defence. The full report is `results/exp7_report.html`; the tables for the paper are in `paper/dpf-addendum/exp7_section.tex`.

| Defence | Manipulations caught |
|---|---|
| No protection | 0 % |
| DPF detector (Module 2, trained on the paper's synthetic data) | 48.5 % (95 % CI 42.5–54.5), with 50 % false positives on untouched photos |
| DPF provenance (Module 1) | 100 %, but the forged pixels remain usable |
| Quantum seal, three attacker strategies | 100 % (95 % CI 98.6–100), and the viewer outputs noise |

Further findings:
- When the attacker re-encrypts with the key recovered from a *public* seal, a naive viewer shows the forgery. The compliant viewer catches it twice over: the signature check and the quantum-circuit check each fail on 100 % of cases.
- In restricted mode, outsiders opened 0 of 24 seals.
- Watermark on real photos: 46.9 dB PSNR and BER 0. It survives local edits but not resampling or cropping (BER ≈ 0.5).
- Seal and open take 14 ms and 17 ms per 768×512 photo, with +3.3 kB per file.

**Hardware attestation** (FakeBrisbane noise model, 4,000 shots):

| Layers | ECR gates | Result |
|---:|---:|---|
| 1 | 26 | Separates genuine from one-pixel-changed fingerprints perfectly; margin 0.25 TVD |
| 2 | 58 | Still separates, but the margin is only about 0.02–0.05 TVD |
| 4 (default) | 125 | Not reliable: 83–94 % accuracy across runs |

→ Use a separate 1-layer attestation circuit for real hardware (Phase 4).

## 5. Threat model and limitations (state these in the paper)

1. **Public mode is not confidential.** Anyone can open an untampered public seal, edit the pixels and publish them *unsealed* or under their own key. QSeal guarantees that such output never verifies as the trusted capture. It does not stop editing. Use restricted mode when the source material itself must be protected.
2. **Analog hole.** Displayed pixels can be recaptured. The DPF watermark and registry still apply to recaptures only as far as the watermark survives (it does not survive JPEG; see Exp. 2b).
3. **Key security is everything.** A stolen device key can seal anything. Keys must live in a secure element (Android StrongBox, Apple Secure Enclave, TPM, HSM). Compromised devices must be revoked in the trust store or on chain.
4. **The DPF calibrated PQ stand-in is not secure.** Its "public key" contains the HMAC seed, so anyone holding the trust store could forge seals. Any real deployment must use `DPF_USE_OQS=1`, `oqs:ML-DSA-65`, or at minimum `ed25519`.
5. **The circuit is not a secret.** It is classically simulable at 8–16 qubits, by design, so verifiers can check it. Do not describe it as quantum encryption or quantum self-destruction.
6. **Restricted mode uses X25519 (classical).** ML-KEM-768 (FIPS 203) is the post-quantum replacement (Phase 1).
7. **The container is lossless.** Any transcoding (social-media JPEG recompression, resizing) destroys the seal by design. Platforms must carry the `.qsimg` as is or verify at upload, which is the same distribution problem C2PA faces.

## 6. Operating plan

**Roles**
- **Device maker / trusted capture device:** key in a secure element, sealing in the camera pipeline, optional QRNG chip.
- **Registry operator:** DPF `MediaRegistry`, device enrolment and revocation, Merkle batches of container hashes.
- **Viewer / verifier:** a library, browser extension or platform upload checker that runs `open_seal`.
- **Governance:** DPF Module 4 handles `R5-qseal-destroyed` incidents.

**Lifecycle**
1. **Enrol.** The device generates its key inside the secure element. The registry records `device_id → public key` (signed by the maker) on chain.
2. **Capture and seal.** The camera pipeline produces lossless RGB. DPF `publish()` signs, watermarks and registers it. The device seals the watermarked pixels, and the container hash goes into the next Merkle batch (197 gas per item).
3. **Distribute** the `.qsimg`, or the image plus a sidecar, as a C2PA assertion.
4. **Open.** The viewer runs the six checks. If all pass, it shows the exact pixels and DPF `verify()` confirms provenance. If any fails, it shows noise, wipes the buffer, optionally purges the file and raises an incident.
5. **Revoke.** A lost or compromised device is revoked, and seals made after the revocation time are rejected.

## 7. Implementation roadmap

| Phase | Work | Status |
|---|---|---|
| 0 | Reference implementation: circuit, AONT container, restricted mode, purge, DPF bridge, CLI, 22 tests, Experiment 6 | **Done (this delivery)** |
| 1 | Real post-quantum crypto: liboqs ML-DSA-65 / Falcon-512 signatures, ML-KEM-768 recipient wrap; constant-time review | 2–4 weeks |
| 2 | Device integration: Android app with StrongBox key + CameraX RAW capture, sealing at capture; optional QRNG chip via `HardwareQRNG` | 1–2 months |
| 3 | Distribution: QSeal as a C2PA custom assertion; browser extension / web viewer; platform upload verifier; registry for revocation | 2–3 months |
| 4 | Quantum hardware attestation: run QSC on IBM Quantum via `QiskitQRNG`/SamplerV2; calibrate a total-variation-distance threshold for noisy fingerprints; measure QRNG throughput | 1 month (needs an IBM Quantum account) |
| 5 | Research: no-cloning quantum tokens for media, QKD between device and registry | Long term |

## 8. How to run

```bash
pip install -r requirements.txt qiskit qiskit-aer   # qiskit optional
python -m pytest tests/test_quantum_seal.py -q        # 22 tests
python -m experiments.exp6_quantum_seal               # writes results/exp6_*.csv
python -m src.quantum_seal demo --out qseal_demo      # visual demo
python -m src.quantum_seal keygen camera.key --label "Camera A" --alg ed25519
python -m src.quantum_seal enroll camera.key trust.json
python -m src.quantum_seal seal photo.png photo.qsimg --key camera.key --qrng aer
python -m src.quantum_seal open photo.qsimg out.png --trust trust.json --purge
python -m src.quantum_seal circuit photo.qsimg        # print embedded OpenQASM
```

Real IBM hardware entropy:

```python
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
backend = QiskitRuntimeService().least_busy(operational=True)
qrng = QiskitQRNG(sampler=SamplerV2(mode=backend), backend=backend)
blob = seal(image, device, entropy=qrng)
```

## 9. Suggested wording for the paper

> "We add a sealed distribution layer (QSeal). The capture device encrypts the image under an all-or-nothing package transform, signs it with its post-quantum key, and embeds an image-bound quantum circuit whose OpenQASM description and output fingerprint are derived from the pixels. Any modification of the sealed file renders the entire image unrecoverable (Experiment 6: 100 % of 1,000 single-bit tampers destroyed; naive decoding correlation ≤ 0.001). The circuit serves as a verifiable binding descriptor and as a source of quantum entropy when executed on quantum hardware; the security of the seal rests on standard and post-quantum cryptography."

Avoid the phrases "quantum self-destruction", "quantum-encrypted image" and "deepfake-proof". The limits in Section 5 would expose them to reviewers.
