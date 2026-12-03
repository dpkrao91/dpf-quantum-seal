#!/usr/bin/env bash
# Fetch the public benchmark photos used by Experiments 7-8 (Quantum Seal paper).
# They are not redistributed in this repository. Sources and commits: data/bench/README.md
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

git clone --depth 1 https://github.com/threeonetree/mini-imagenet-and-kodak-datasets.git "$TMP/kodak"
mkdir -p "$ROOT/data/kodak"
cp "$TMP"/kodak/kodak/kodim*.png "$ROOT/data/kodak/"

git clone --depth 1 https://github.com/BIDS/BSDS500.git "$TMP/bsds"
mkdir -p "$ROOT/data/bench/bsds500"
for s in train val test; do
  for f in "$TMP"/bsds/BSDS500/data/images/$s/*.jpg; do cp "$f" "$ROOT/data/bench/bsds500/${s}_$(basename "$f")"; done
done

git clone --depth 1 https://github.com/jbhuang0604/SelfExSR.git "$TMP/sr"
for pair in "Urban100/image_SRF_2:urban100" "Sun-Hays80/image_SRF_8:sunhays80" "Set14/image_SRF_2:set14" "Set5/image_SRF_2:set5"; do
  src="${pair%%:*}"; dst="${pair##*:}"
  mkdir -p "$ROOT/data/bench/$dst"
  cp "$TMP"/sr/data/$src/*HR.png "$ROOT/data/bench/$dst/"
done

echo "kodak: $(ls "$ROOT/data/kodak"/*.png | wc -l) (expect 24)"
for d in bsds500 urban100 sunhays80 set14 set5; do echo "$d: $(ls "$ROOT/data/bench/$d" | wc -l)"; done
echo "expected: bsds500 500, urban100 100, sunhays80 80, set14 14, set5 5"
sha256sum "$ROOT/data/kodak/kodim01.png" | grep -q a56e27cbf5f843c048b6af1d6e090760e9c92fadba88b7dee0205918a37523bd \
  && echo "kodim01.png checksum OK" || echo "WARNING: kodim01.png checksum differs from the published run"
