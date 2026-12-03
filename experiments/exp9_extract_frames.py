"""Experiment 9, stage 1: extract aligned real/deepfake frames from
FaceForensics++ and Celeb-DF (v2) into a compact, lossless cache.

Run this where the videos are (your PC, a lab server or Colab). It needs only
numpy and OpenCV (pip install numpy opencv-python-headless). The cache it
writes is all that stage 2 (exp9_real_deepfakes.py) reads, so the videos never
have to be moved.

Neither dataset is redistributed. Request access from the authors:
  FaceForensics++  https://github.com/ondyari/FaceForensics  (Google form -> download script)
                   python download-FaceForensics.py <FFPP_ROOT> -d all -c c23 -t videos
  Celeb-DF (v2)    https://github.com/yuezunli/celeb-deepfakeforensics (request form)

Expected layouts
  FFPP_ROOT/original_sequences/youtube/<c>/videos/000.mp4
  FFPP_ROOT/manipulated_sequences/<Method>/<c>/videos/<target>_<source>.mp4
        Method in Deepfakes, Face2Face, FaceSwap, NeuralTextures, FaceShifter
        (<target> is the original sequence whose frames were manipulated)
  CELEB_ROOT/Celeb-real/id<T>_<NNNN>.mp4
  CELEB_ROOT/Celeb-synthesis/id<T>_id<S>_<NNNN>.mp4   (made from Celeb-real/id<T>_<NNNN>.mp4)
  CELEB_ROOT/YouTube-real/<NNNNN>.mp4
  CELEB_ROOT/List_of_testing_videos.txt                ("<label> <relative path>", 1 = real)

Splits
  FF++: the official train/val/test pairs (experiments/ffpp_splits/*.json, from the
        FaceForensics repository). A pair [a, b] covers originals a and b and fakes a_b, b_a.
  Celeb-DF: the official test list; train = all other videos.

Output (one .npz per original video, lossless uint8)
  <OUT>/<dataset>/<split>/<video_id>.npz  with arrays
      crop_real, crop__<Method>   (K, 224, 224, 3) face crops from the full-resolution
                                  frames (Haar box of the original frame, reused for the fake)
      face_found                  (K,) 1 if a face was detected
      frame_idx                   (K,)
    test split only (or --full-frames-train):
      real              (K, H, W, 3)   sampled frames of the original video
      fake__<Method>    (K, H, W, 3)   the same frame indices of each deepfake made from it
  plus <OUT>/<dataset>/<split>/index.csv

Frames are resized so that the long side is at most --max-side pixels (same
resize for real and fake), and cropped to even sizes.

Example
  python -m experiments.exp9_extract_frames --ffpp D:/data/FF++ --celeb D:/data/Celeb-DF-v2 \
      --out data/realfakes --frames 4 --max-side 384 --splits test train
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

FFPP_METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "FaceShifter"]
SPLITS_DIR = Path(__file__).resolve().parent / "ffpp_splits"


# ------------------------------------------------------------------ video io
def read_frames(path: Path, idx: list[int]) -> list[np.ndarray] | None:
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    out, want, i = [], set(idx), 0
    while len(out) < len(idx):
        ok, fr = cap.read()
        if not ok:
            break
        if i in want:
            out.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        i += 1
    cap.release()
    return out if len(out) == len(idx) else None


def frame_count(path: Path) -> int:
    import cv2
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def sample_idx(n: int, k: int, start: int = 10, tail: int = 5) -> list[int]:
    """k evenly spaced frame indices in [0, n), skipping the first and last
    frames (fades) when the video is long enough."""
    if n <= 0:
        return []
    k = min(k, n)
    lo = start if n - start - tail >= k else 0
    hi = n - 1 - (tail if n - lo - tail >= k else 0)
    return sorted({int(round(x)) for x in np.linspace(lo, hi, k)})


def resize_even(frames: list[np.ndarray], max_side: int, shape=None) -> np.ndarray:
    import cv2
    h, w = frames[0].shape[:2]
    if shape is None:
        s = min(1.0, max_side / max(h, w))
        nh, nw = int(round(h * s)), int(round(w * s))
        shape = (nh - nh % 2, nw - nw % 2)
    out = [fr if fr.shape[:2] == shape else
           cv2.resize(fr, (shape[1], shape[0]), interpolation=cv2.INTER_AREA) for fr in frames]
    return np.stack([np.ascontiguousarray(f[: shape[0], : shape[1]]) for f in out]).astype(np.uint8)


# ------------------------------------------------------------------ face crops
CROP = 224


def face_crop_boxes(frames):
    """Haar face box per frame, enlarged 1.3x; centred square if no face."""
    import cv2
    casc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    boxes = []
    for fr in frames:
        g = cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY)
        r = casc.detectMultiScale(g, 1.1, 5, minSize=(30, 30))
        h, w = g.shape
        if len(r):
            x, y, bw, bh = max(r, key=lambda b: b[2] * b[3])
            cx, cy, s = x + bw / 2, y + bh / 2, 1.3 * max(bw, bh)
        else:
            cx, cy, s = w / 2, h / 2, 0.6 * min(h, w)
        x0, y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
        x1, y1 = int(min(w, cx + s / 2)), int(min(h, cy + s / 2))
        boxes.append((x0, y0, x1, y1, int(len(r) > 0)))
    return boxes


def crop(fr, b):
    import cv2
    x0, y0, x1, y1, _ = b
    return cv2.resize(fr[y0:y1, x0:x1], (CROP, CROP), interpolation=cv2.INTER_AREA)


# ------------------------------------------------------------------ datasets
def ffpp_jobs(root: Path, comp: str, split: str):
    pairs = json.loads((SPLITS_DIR / f"{split}.json").read_text())
    targets = sorted({x for p in pairs for x in p})
    orig_dir = root / "original_sequences" / "youtube" / comp / "videos"
    for t in targets:
        fakes = {}
        for m in FFPP_METHODS:
            d = root / "manipulated_sequences" / m / comp / "videos"
            hits = sorted(d.glob(f"{t}_*.mp4")) if d.exists() else []
            if hits:
                fakes[m] = hits[0]
        yield t, orig_dir / f"{t}.mp4", fakes


def celeb_jobs(root: Path, split: str):
    test = set()
    lst = root / "List_of_testing_videos.txt"
    if lst.exists():
        for line in lst.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) == 2:
                test.add(parts[1].replace("\\", "/"))
    reals = sorted((root / "Celeb-real").glob("id*_*.mp4"))
    synth = sorted((root / "Celeb-synthesis").glob("id*_id*_*.mp4"))
    by_target: dict[str, list[Path]] = {}
    pat = re.compile(r"^(id\d+)_(id\d+)_(\d+)$")
    for f in synth:
        mobj = pat.match(f.stem)
        if mobj:
            by_target.setdefault(f"{mobj.group(1)}_{mobj.group(3)}", []).append(f)
    for r in reals:
        rel_real = f"Celeb-real/{r.name}"
        fakes = by_target.get(r.stem, [])
        in_test = rel_real in test or any(f"Celeb-synthesis/{f.name}" in test for f in fakes)
        if (split == "test") != in_test:
            continue
        yield r.stem, r, ({"CelebDF": fakes[0]} if fakes else {})
    # YouTube-real: authentic only (no deepfake is made from them)
    for r in sorted((root / "YouTube-real").glob("*.mp4")):
        if (split == "test") == (f"YouTube-real/{r.name}" in test):
            yield f"yt{r.stem}", r, {}


# ------------------------------------------------------------------ main
def extract(jobs, out_dir: Path, k: int, max_side: int, limit: int, frames: bool = True):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, n_ok = [], 0
    for vid, real_path, fakes in jobs:
        if limit and n_ok >= limit:
            break
        dst = out_dir / f"{vid}.npz"
        if dst.exists():
            n_ok += 1
            continue
        if not real_path.exists():
            rows.append({"video": vid, "status": "missing"}); continue
        n = frame_count(real_path)
        idx = sample_idx(n, k)
        real = read_frames(real_path, idx)
        if real is None:
            rows.append({"video": vid, "status": "unreadable"}); continue
        boxes = face_crop_boxes(real)               # on full-resolution frames
        arr = {"frame_idx": np.array(idx), "face_found": np.array([b[4] for b in boxes]),
               "crop_real": np.stack([crop(f, b) for f, b in zip(real, boxes)])}
        if frames:
            arr["real"] = resize_even(real, max_side)
        shape = arr["real"].shape[1:3] if frames else None
        for m, fp in fakes.items():
            fr = read_frames(fp, idx)
            if fr is not None and fr[0].shape == real[0].shape:
                arr[f"crop__{m}"] = np.stack([crop(f, b) for f, b in zip(fr, boxes)])
                if frames:
                    arr[f"fake__{m}"] = resize_even(fr, max_side, shape)
        n_fake = sum(key.startswith("crop__") for key in arr)
        if fakes and n_fake == 0:
            rows.append({"video": vid, "status": "no aligned fake"}); continue
        np.savez_compressed(dst, **arr)
        n_ok += 1
        h, w = shape if frames else real[0].shape[:2]
        rows.append({"video": vid, "status": "ok" if n_fake else "real only", "frames": len(idx),
                     "h": h, "w": w,
                     "methods": ";".join(k2[6:] for k2 in arr if k2.startswith("crop__"))})
        print(f"  {out_dir.parent.name}/{out_dir.name}/{vid}: {len(idx)} frames, "
              f"{n_fake} fake version(s){'' if frames else ', crops only'}", flush=True)
    if rows:
        with open(out_dir / "index.csv", "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["video", "status", "frames", "h", "w", "methods"])
            if fh.tell() == 0:
                w.writeheader()
            w.writerows(rows)
    return n_ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ffpp", type=Path, help="FaceForensics++ root")
    ap.add_argument("--celeb", type=Path, help="Celeb-DF v2 root")
    ap.add_argument("--out", type=Path, default=Path("data/realfakes"))
    ap.add_argument("--compression", default="c23")
    ap.add_argument("--frames", type=int, default=4, help="frames per video")
    ap.add_argument("--max-side", type=int, default=384)
    ap.add_argument("--splits", nargs="+", default=["test", "train"])
    ap.add_argument("--limit", type=int, default=0, help="max videos per dataset/split (0 = all)")
    ap.add_argument("--full-frames-train", action="store_true",
                    help="also store full frames for train/val (default: face crops only)")
    a = ap.parse_args(argv)
    if not a.ffpp and not a.celeb:
        ap.error("give --ffpp and/or --celeb")
    for split in a.splits:
        if a.ffpp:
            n = extract(ffpp_jobs(a.ffpp, a.compression, split), a.out / "ffpp" / split,
                        a.frames, a.max_side, a.limit, split == "test" or a.full_frames_train)
            print(f"FF++ {split}: {n} videos")
        if a.celeb and split in ("test", "train"):
            n = extract(celeb_jobs(a.celeb, split), a.out / "celebdf" / split,
                        a.frames, a.max_side, a.limit, split == "test" or a.full_frames_train)
            print(f"Celeb-DF {split}: {n} videos")


if __name__ == "__main__":
    sys.exit(main())
