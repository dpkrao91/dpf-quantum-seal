# Kodak-24 benchmark images (not redistributed)

Experiment 7 expects the 24 lossless Kodak PhotoCD images here as
`kodim01.png` ... `kodim24.png` (768x512 or 512x768 RGB).

Source used for the published results: the `kodak/` folder of
https://github.com/threeonetree/mini-imagenet-and-kodak-datasets
(commit 7c57076f). Check: SHA-256 of kodim01.png =
a56e27cbf5f843c048b6af1d6e090760e9c92fadba88b7dee0205918a37523bd.

    git clone --depth 1 https://github.com/threeonetree/mini-imagenet-and-kodak-datasets.git /tmp/k
    cp /tmp/k/kodak/*.png data/kodak/
