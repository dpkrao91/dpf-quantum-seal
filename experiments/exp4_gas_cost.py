"""
Experiment 4 -- Gas Cost (Per-item vs.\\ Batched).

Computes the per-item Ethereum gas cost of registering media in two layouts:

  * per-item:  the layout proposed by Alkhatib (2025) -- each (signature,
               metadata) record committed individually on-chain.
  * batched:   our Merkle-batched layout -- N items anchored under a single
               32-byte SHA3-256 root.

Gas comes from the model in src/blockchain/blockchain_sim.py, which follows
the MediaRegistry contract under the post-Berlin schedule. The figures depend
only on byte sizes, so they are identical on every machine.
experiments/evm_check/ re-runs the same calls on a real EVM.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

from src.blockchain.blockchain_sim import BlockchainSim
from src.crypto.dsa_wrapper import ALGORITHMS

BATCH_SIZE = 256
METADATA_BYTES = 213


def signature_bytes(alg: str) -> bytes:
    """Stand-in signature of the scheme's size.

    Real signatures look like random bytes, almost none of them zero. Zero
    bytes are much cheaper in both calldata and storage, so an all-zero
    placeholder would understate the cost. These bytes are a deterministic
    pseudo-random stream, so every run (and the EVM check) uses the same input.
    """
    size = ALGORITHMS[alg].sig_size
    out = bytearray()
    counter = 0
    while len(out) < size:
        out += hashlib.sha3_512(f"{alg}-{counter}".encode()).digest()
        counter += 1
    return bytes(out[:size])


def media_hash(alg: str) -> bytes:
    return hashlib.sha3_256(f"item-{alg}".encode()).digest()


def metadata_bytes() -> bytes:
    return b"x" * METADATA_BYTES


def per_item_cost(alg: str) -> int:
    """Gas of registerMedia + setStatus for one record (reference layout)."""
    sim = BlockchainSim()
    h = media_hash(alg)
    r1 = sim.register_media(h, signature_bytes(alg), metadata_bytes())
    r2 = sim.set_status(h, "authentic")
    return r1.total + r2.total


def batch_leaves() -> list[bytes]:
    return [hashlib.sha3_256(f"leaf-{i}".encode()).digest()
            for i in range(BATCH_SIZE)]


def batched_total_cost() -> int:
    """Gas of one publishBatch call (independent of the signature scheme)."""
    receipt, _ = BlockchainSim().publish_batch(batch_leaves())
    return receipt.total


def main(out_path: Path = Path("results/exp4_gas_cost.csv"),
         use_canonical: bool = False) -> None:
    """Compute per-item and Merkle-batched gas for every DSA.

    Both figures come from the gas simulator and depend only on byte sizes,
    so the result is identical on every machine. `use_canonical` is accepted
    for symmetry with the other drivers and is ignored.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    batched_total = batched_total_cost()
    batched_amortised = batched_total // BATCH_SIZE
    with open(out_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["algorithm", "per_item_gas", "batched_gas_total",
                    "batch_size_N", "batched_gas_amortised", "saving_ratio"])
        for alg in ALGORITHMS:
            per_item = per_item_cost(alg)
            w.writerow([alg, per_item, batched_total, BATCH_SIZE,
                        batched_amortised, per_item // batched_amortised])
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
