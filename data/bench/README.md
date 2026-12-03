# Benchmark images for Experiment 8 (not redistributed)

| Folder | Images | Source (public GitHub mirror, commit) |
|---|---|---|
| ../kodak | 24 | threeonetree/mini-imagenet-and-kodak-datasets `kodak/` (7c57076f) |
| bsds500 | 500 | BIDS/BSDS500 `BSDS500/data/images/{train,val,test}` (a04b7c6c); files prefixed with the split name |
| urban100 | 100 | jbhuang0604/SelfExSR `data/Urban100/image_SRF_2/*HR.png` (8f6dd8c1) |
| sunhays80 | 80 | jbhuang0604/SelfExSR `data/Sun-Hays80/image_SRF_8/*HR.png` |
| set14 | 14 | jbhuang0604/SelfExSR `data/Set14/image_SRF_2/*HR.png` |
| set5 | 5 | jbhuang0604/SelfExSR `data/Set5/image_SRF_2/*HR.png` |

    git clone --depth 1 https://github.com/BIDS/BSDS500.git /tmp/bsds
    for s in train val test; do for f in /tmp/bsds/BSDS500/data/images/$s/*.jpg; do cp "$f" bsds500/${s}_$(basename $f); done; done
    git clone --depth 1 https://github.com/jbhuang0604/SelfExSR.git /tmp/sr
    cp /tmp/sr/data/Urban100/image_SRF_2/*HR.png urban100/
    cp /tmp/sr/data/Sun-Hays80/image_SRF_8/*HR.png sunhays80/
    cp /tmp/sr/data/Set14/image_SRF_2/*HR.png set14/
    cp /tmp/sr/data/Set5/image_SRF_2/*HR.png set5/
