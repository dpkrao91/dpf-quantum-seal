"""Shared measurement code for the v2 experiments (exp10 photographs, exp12
FaceForensics++ / Celeb-DF). Everything here works on one authentic image and
a dict {name: forged image of the same shape}.

    world()            manufacturer root, certified secure element, gate, roots
    seal_matrix()      v2 seal: authentic path, bit flips, S1/S2/S3 per forgery,
                       revocation, fingerprint distance of every forgery
    ablation()         conventional constructions against the same attacks
    stream_trial()     chained stream with one tampered / replaced / dropped segment
"""
from __future__ import annotations

import hashlib
import hmac
import os
import time

import numpy as np

from src.qseal2 import (KeyGate, Manufacturer, RootTrust, SoftwareSE, hamming, naive2,
                        naive_stream, open2, open_stream, phash, seal2, seal_stream)
from src.qseal2 import attacks
from src.qseal2.seal2 import _contexts
from src.quantum_seal.container import _chacha, _kcv, _sha3, _xor, blob_asset_id
from src.quantum_seal.device import _keygen, sign as _sign, verify as _verify


def world():
    m = Manufacturer()
    se = SoftwareSE(); m.provision(se)
    roots = RootTrust(); roots.add_root(m)
    return {"m": m, "se": se, "roots": roots, "gate": KeyGate(),
            "ed": _keygen("ed25519"), "ed_att": _keygen("ed25519")}


def corr(a, b, step=5) -> float:
    """|Pearson r| on a subsample of bytes; 0 for constant input."""
    x = np.frombuffer(a, np.uint8)[::step].astype(np.float32) if isinstance(a, bytes) \
        else a.ravel()[::step].astype(np.float32)
    y = np.frombuffer(b, np.uint8)[::step].astype(np.float32) if isinstance(b, bytes) \
        else b.ravel()[::step].astype(np.float32)
    if x.std() == 0 or y.std() == 0 or len(x) != len(y):
        return 0.0
    return abs(float(np.corrcoef(x, y)[0, 1]))


# ------------------------------------------------------------- v2 seal matrix
def seal_matrix(img, fakes, W, meta, rng, flips=5, single_pass=False):
    se, roots, gate = W["se"], W["roots"], W["gate"]
    t0 = time.perf_counter(); blob = seal2(img, se, meta, gate=gate, roots=roots, single_pass=single_pass)
    t_seal = time.perf_counter() - t0
    t0 = time.perf_counter(); op = open2(bytes(bytearray(blob)), roots, gate=gate)
    t_open = time.perf_counter() - t0
    fp = phash(img)
    destroyed = worst = 0
    for _ in range(flips):
        x = attacks.flip(blob, rng)
        destroyed += int(not open2(x, roots, gate=gate).intact)
        try:
            worst = max(worst, corr(naive2(x, gate=gate), img))
        except Exception:  # noqa: BLE001  unparsable header: nothing decodes
            pass
    a = {"seal_ok": int(op.intact and np.array_equal(op.image, img)),
         "no_gate_opened": int(open2(blob, roots).intact),
         "bitflips": flips, "bitflips_destroyed": destroyed, "bitflip_naive_max_corr": round(worst, 4),
         "seal_ms": round(1e3 * t_seal, 2), "open_ms": round(1e3 * t_open, 2),
         "overhead_bytes": len(blob) - img.nbytes, "phash": fp.hex()}
    rows = []
    for name, fake in fakes.items():
        f1, f2 = attacks.s1(blob, img, fake), attacks.s2(blob, fake, gate=gate)
        r1, r2 = open2(f1, roots, gate=gate), open2(f2, roots, gate=gate)
        r3 = open2(attacks.s3(fake, meta), roots, gate=gate)
        n2 = naive2(f2, gate=gate)                 # lax decoder that follows the format
        rows.append({"forgery": name,
                     "changed_px_pct": round(100 * float(np.any(fake != img, axis=-1).mean()), 2),
                     "s1_destroyed": int(not r1.intact), "s2_destroyed": int(not r2.intact),
                     "s3_destroyed": int(not r3.intact),
                     "s2_sig_failed": int(not r2.checks.get("signature", False)),
                     "s2_circuit_failed": int(not r2.checks.get("quantum_circuit", False)),
                     "s2_gate_refused": int(not r2.checks.get("key_gate", True)),
                     "s2_lax_shows_fake": int(corr(n2, fake) > 0.5),
                     "s1_lax_shows_fake": int(corr(naive2(f1, gate=gate), fake) > 0.5),
                     "phash_dist": hamming(fp, phash(fake))})
    gate.revoke_asset(blob_asset_id(blob))         # owner retracts the capture
    a["revoked_opened"] = int(open2(blob, roots, gate=gate).intact)
    a["revoked_lax_corr"] = round(corr(naive2(blob, gate=gate), img), 4)
    return a, rows


# ------------------------------------------------------------------ ablation
KINDS = ["signed-plain", "encrypt-then-sign", "encrypt-then-MAC+sign", "AONT(ciphertext)+sign",
         "seal v1 (signature in mask)", "seal v2 (mask + registry gate)"]
ATTACKS = ["bit flip", "strip signature", "replace signature", "S1 in-place edit",
           "S2 re-encrypt"]


def _msg(c):
    return hashlib.sha3_512(c["hdr"] + c["ct"] + c.get("kcv", b"")).digest()


def _mask(c):
    k = c["kind"]
    if k == KINDS[3]:
        return _sha3(c["hdr"], c["ct"])
    if k in KINDS[4:]:
        return _sha3(c["hdr"], c["ct"], c["kcv"], c["sig"])
    return b"\x00" * 32


def _asset(c):
    return _sha3(b"asset", c["hdr"], c["ct"], c["kcv"], c["sig"])


def _make(kind, P, W, reg):
    K, nonce = os.urandom(32), os.urandom(16)
    c = {"kind": kind, "hdr": b'{"n":"' + nonce.hex().encode() + b'"}', "nonce": nonce}
    c["ct"] = P if kind == KINDS[0] else _chacha(K, nonce, P)
    if kind in KINDS[4:]:
        c["kcv"] = _kcv(K)
    c["sig"] = _sign("ed25519", W["ed"][1], _msg(c))
    if kind == KINDS[2]:
        c["tag"] = hmac.new(K, c["hdr"] + c["ct"], hashlib.sha3_256).digest()
    c["key"] = _xor(K, _mask(c))
    if kind == KINDS[5]:
        reg[_asset(c)] = os.urandom(32)
        c["key"] = _xor(c["key"], reg[_asset(c)])
    return c


def _key(c, reg):
    k = _xor(c["key"], _mask(c))
    if c["kind"] == KINDS[5]:
        k = _xor(k, reg.get(_asset(c), b"\x00" * 32))     # no share for unknown asset
    return k


def _naive(c, reg):
    return c["ct"] if c["kind"] == KINDS[0] else _chacha(_key(c, reg), c["nonce"], c["ct"])


def _strict(c, W, reg):
    ok = _verify("ed25519", W["ed"][0], _msg(c), c["sig"])
    k = _key(c, reg)
    if c["kind"] == KINDS[2]:
        ok &= hmac.compare_digest(c["tag"], hmac.new(k, c["hdr"] + c["ct"], hashlib.sha3_256).digest())
    if c["kind"] in KINDS[4:]:
        ok &= _kcv(k) == c["kcv"]
    if c["kind"] == KINDS[5]:
        ok &= _asset(c) in reg
    return bool(ok)


def _attack(c, name, P, F, W, reg, rng):
    d = dict(c)
    if name == ATTACKS[0]:
        x = bytearray(d["ct"]); x[int(rng.integers(len(x)))] ^= 1 << int(rng.integers(8))
        d["ct"] = bytes(x)
    elif name == ATTACKS[1]:
        d["sig"] = b"\x00" * len(d["sig"])
    elif name == ATTACKS[2]:
        d["sig"] = _sign("ed25519", W["ed_att"][1], _msg(d))
    elif name == ATTACKS[3]:
        d["ct"] = (np.frombuffer(d["ct"], np.uint8) ^ np.frombuffer(P, np.uint8)
                   ^ np.frombuffer(F, np.uint8)).tobytes()
    else:                                    # S2: knows K, rebuilds all it can
        k = _key(c, reg)
        share = reg.get(_asset(c), b"\x00" * 32) if c["kind"] == KINDS[5] else b"\x00" * 32
        d["ct"] = F if c["kind"] == KINDS[0] else _chacha(k, c["nonce"], F)
        if c["kind"] == KINDS[2]:
            d["tag"] = hmac.new(k, d["hdr"] + d["ct"], hashlib.sha3_256).digest()
        d["key"] = _xor(_xor(k, _mask(d)), share)
    return d


def ablation(img, fake, W, rng):
    """For each construction and attack: what a lax decoder shows, and whether
    a strict verifier accepts."""
    P, F = img.tobytes(), fake.tobytes()
    out = []
    for kind in KINDS:
        reg = {}
        c = _make(kind, P, W, reg)
        assert _naive(c, reg) == P and _strict(c, W, reg)
        for at in ATTACKS:
            d = _attack(c, at, P, F, W, reg, rng)
            n = _naive(d, reg)
            co, cf = corr(n, P), corr(n, F)
            shows_fake = int(cf > 0.5 and cf >= co and at in ATTACKS[3:])
            out.append({"construction": kind, "attack": at,
                        "lax_usable": int(max(co, cf) > 0.5), "lax_shows_forgery": shows_fake,
                        "strict_accepts": int(_strict(d, W, reg))})
    return out


# ------------------------------------------------------------------- streams
def stream_trial(frames, fakes, W, rng, anchor_every=0):
    """Seal a chain; tamper with one segment three ways; count what survives.
    ``fakes[j]`` is the forged version of frame j (same shape)."""
    se, roots = W["se"], W["roots"]
    blobs = seal_stream(frames, se, anchor_every=anchor_every)
    segs, trailer = blobs[:-1], blobs[-1]
    n = len(segs)
    base = open_stream(blobs, roots)
    j = int(rng.integers(0, n - 1)) if n > 1 else 0
    group_end = n if not anchor_every else min(n, (j // anchor_every + 1) * anchor_every)
    rows = []
    variants = {"bit flip": lambda: segs[:j] + [attacks.flip(segs[j], rng)] + segs[j + 1:],
                "S2 replace frame": lambda: segs[:j] + [attacks.s2(segs[j], fakes[j], context=_contexts(segs)[j])] + segs[j + 1:],
                "drop segment": lambda: segs[:j] + segs[j + 1:]}
    for name, make in variants.items():
        bad = make()
        r = open_stream(bad + [trailer], roots)
        nv = naive_stream(bad)
        off = 1 if name == "drop segment" else 0          # received index -> original index
        later = [(i, i + off) for i in range(j + (0 if off else 1), len(bad)) if i + off < group_end]
        rows.append({"attack": name, "segments": n, "anchor_every": anchor_every, "tampered": j,
                     "authentic_all_ok": int(base.complete and all(base.intact)),
                     "before_intact": int(all(r.intact[:j])),
                     "tampered_destroyed": int(off == 1 or not r.intact[j]),
                     "later_in_group": len(later),
                     "later_destroyed": int(sum(not r.intact[i] for i, _ in later)),
                     "later_lax_max_corr": round(max([corr(nv[i], frames[o]) for i, o in later
                                                      if nv[i].shape == frames[o].shape] or [0.0]), 4),
                     "next_group_intact": int(all(r.intact[i] for i in range(len(bad)) if i + off >= group_end)),
                     "trailer_complete": int(r.complete)})
    return rows
