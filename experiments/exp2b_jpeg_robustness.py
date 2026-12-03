"""
Experiment 2b -- Watermark survival under JPEG re-encoding.

Embeds the 891-byte Falcon payload at the default operating point (step 16,
redundancy 3) into the 20 watermark hosts, re-encodes each watermarked image
as JPEG at several quality settings, and tries to extract the payload.

The earlier manuscript stated, without data, that the watermark survives JPEG
at quality 80. It does not: this experiment records what actually happens.
"""
from __future__ import annotations

import csv
import io
from pathlib import Path

import numpy as np
from PIL import Image

from data.generate_synthetic import make_authentic
from src.watermarking.dwt_svd_hybrid import embed, extract, pack_payload

QUALITIES = [95, 90, 80, 70]
N_HOSTS = 20
STEP, REDUNDANCY = 16, 3


def _payload() -> bytes:
    # Fixed stand-in for a 666-byte Falcon signature plus 213-byte metadata.
    sig = bytes((i * 151 + 7) % 256 for i in range(666))
    return pack_payload(sig, b"x" * 213)


def main(out_path: Path = Path("results/exp2_jpeg_robustness.csv")) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = _payload()
    n_bits = len(payload) * 8
    marked = [embed(make_authentic(i), payload, step=STEP, redundancy=REDUNDANCY)
              for i in range(N_HOSTS)]
    with open(out_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["jpeg_quality", "mean_bit_error_rate", "hosts_recovered", "hosts"])
        for q in QUALITIES:
            bers, ok = [], 0
            for wm in marked:
                buf = io.BytesIO()
                Image.fromarray(wm).save(buf, format="JPEG", quality=q)
                buf.seek(0)
                img = np.asarray(Image.open(buf).convert("RGB"))
                rec = extract(img, len(payload), step=STEP, redundancy=REDUNDANCY)
                errors = sum(bin(a ^ b).count("1") for a, b in zip(rec, payload))
                bers.append(errors / n_bits)
                ok += int(rec == payload)
            w.writerow([q, f"{np.mean(bers):.3f}", ok, N_HOSTS])
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
