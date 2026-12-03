"""Write the exact inputs and modelled gas of Experiment 4 to JSON, so that
check.js can replay the same calls on a real EVM and compare."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from experiments.exp4_gas_cost import (
    BATCH_SIZE, batch_leaves, media_hash, metadata_bytes, signature_bytes,
)
from src.blockchain.blockchain_sim import BlockchainSim
from src.crypto.dsa_wrapper import ALGORITHMS


def main(out: Path = Path("experiments/evm_check/inputs.json")) -> None:
    items = []
    for alg in ALGORITHMS:
        h, sig, meta = media_hash(alg), signature_bytes(alg), metadata_bytes()
        sim = BlockchainSim()
        reg = sim.register_media(h, sig, meta).total
        st = sim.set_status(h, "authentic").total
        # A distinct record key and asset hash per scheme, so every call
        # writes fresh slots, as the model assumes.
        key2 = hashlib.sha3_256(b"asset-record-" + h).digest()
        asset = hashlib.sha3_256(b"asset-" + h).digest()
        sim2 = BlockchainSim()
        reg_asset = sim2.register_media(key2, sig, meta, asset_hash=asset).total
        items.append({"algorithm": alg, "media_hash": h.hex(), "signature": sig.hex(),
                      "metadata": meta.hex(), "asset_key": key2.hex(),
                      "asset_hash": asset.hex(), "model_register": reg,
                      "model_set_status": st, "model_register_with_asset": reg_asset})
    leaves = batch_leaves()
    sim = BlockchainSim()
    receipt, root = sim.publish_batch(leaves)
    proofs = [{"index": i, "leaf": leaves[i].hex(),
               "proof": [p.hex() for p in sim.merkle_proof(leaves, i)]}
              for i in (0, 1, 127, 255)]
    out.write_text(json.dumps({"items": items, "batch": {
        "root": root.hex(), "n_items": BATCH_SIZE,
        "model_publish_batch": receipt.total, "proofs": proofs}}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
