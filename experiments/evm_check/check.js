// Replays Experiment 4 on a real EVM (Ganache, Shanghai rules) and compares
// the gas actually used with the Python model.
//
//   python -m experiments.evm_check.export_inputs
//   node experiments/evm_check/check.js
//
// Writes results/exp4_evm_check.csv.
const fs = require("fs");
const path = require("path");
const solc = require("solc");
const ganache = require("ganache");
const { ethers } = require("ethers");

const root = path.resolve(__dirname, "..", "..");
const src = fs.readFileSync(path.join(root, "src/blockchain/MediaRegistry.sol"), "utf8");
const inputs = JSON.parse(fs.readFileSync(path.join(__dirname, "inputs.json"), "utf8"));

function compile() {
  const input = { language: "Solidity",
    sources: { "MediaRegistry.sol": { content: src } },
    settings: { optimizer: { enabled: false },
      outputSelection: { "*": { "*": ["abi", "evm.bytecode.object"] } } } };
  const out = JSON.parse(solc.compile(JSON.stringify(input)));
  const errs = (out.errors || []).filter(e => e.severity === "error");
  if (errs.length) throw new Error(errs.map(e => e.formattedMessage).join("\n"));
  const c = out.contracts["MediaRegistry.sol"].MediaRegistry;
  return { abi: c.abi, bytecode: c.evm.bytecode.object, version: solc.version() };
}

const hx = s => "0x" + s;
const status = ethers.encodeBytes32String("authentic");

(async () => {
  const { abi, bytecode, version } = compile();
  const provider = new ethers.BrowserProvider(ganache.provider({
    logging: { quiet: true }, chain: { hardfork: "shanghai" },
    miner: { blockGasLimit: 60000000 } }));
  const signer = await provider.getSigner(0);
  const factory = new ethers.ContractFactory(abi, bytecode, signer);
  const reg = await factory.deploy();
  await reg.waitForDeployment();
  const used = async tx => Number((await (await tx).wait()).gasUsed);

  const rows = [["call", "algorithm", "model_gas", "evm_gas", "difference_pct"]];
  const add = (call, alg, model, evm) =>
    rows.push([call, alg, model, evm, ((evm - model) / evm * 100).toFixed(2)]);

  for (const it of inputs.items) {
    const g1 = await used(reg.registerMedia(hx(it.media_hash), ethers.ZeroHash,
                                            hx(it.signature), hx(it.metadata), { gasLimit: 30e6 }));
    const g2 = await used(reg.setStatus(hx(it.media_hash), status));
    add("registerMedia+setStatus", it.algorithm,
        it.model_register + it.model_set_status, g1 + g2);
    // A second record with an asset hash (the layout the pipeline uses),
    // under its own key and asset hash so every slot it writes is fresh.
    const g3 = await used(reg.registerMedia(hx(it.asset_key), hx(it.asset_hash),
                                            hx(it.signature), hx(it.metadata), { gasLimit: 30e6 }));
    add("registerMedia with asset hash", it.algorithm, it.model_register_with_asset, g3);
  }

  const b = inputs.batch;
  await used(reg.publishBatch(hx(b.root), b.n_items));          // first call initialises the counter
  const gb = await used(reg.publishBatch(hx(b.root), b.n_items)); // steady state
  add("publishBatch (N=256)", "all", b.model_publish_batch, gb);

  let proofsOk = 0;
  for (const p of b.proofs) {
    if (await reg.verifyInclusion(1, hx(p.leaf), p.proof.map(hx))) proofsOk++;
  }
  const bogus = await reg.verifyInclusion(1, "0x" + "01".repeat(32), b.proofs[0].proof.map(hx));

  const csv = rows.map(r => r.join(",")).join("\n") + "\n";
  fs.writeFileSync(path.join(root, "results/exp4_evm_check.csv"), csv);
  console.log(csv);
  console.log(`solc ${version}; Ganache, hardfork shanghai`);
  console.log(`Merkle proofs built in Python that verified on-chain: ${proofsOk}/${b.proofs.length}; bogus leaf accepted: ${bogus}`);
  fs.writeFileSync(path.join(root, "results/exp4_evm_check_proofs.txt"),
    `proofs_verified=${proofsOk}/${b.proofs.length}\nbogus_leaf_accepted=${bogus}\nsolc=${version}\nevm=ganache-shanghai\n`);
})().catch(e => { console.error(e); process.exit(1); });
