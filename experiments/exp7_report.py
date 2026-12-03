"""Build results/exp7_report.html (self-contained) and paper/dpf-addendum/exp7_section.tex
from the Experiment 7 CSVs and figures. Run after exp7_kodak_benchmark."""
from __future__ import annotations

import base64
import csv
import html
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "paper" / "figures"
LABEL = {"face_swap": "Face swap / Poisson splice", "copy_move": "Copy-move",
         "inpaint_removal": "Object removal (inpainting)", "splice_hard": "Hard splice",
         "blur_retouch": "Blur retouch", "colour_grade": "Colour grade",
         "jpeg_q90": "JPEG re-encode Q90", "resample_x0.5": "Resample ×0.5",
         "noise_s2": "Gaussian noise σ=2", "crop_rescale": "Crop 5 % + rescale",
         "one_pixel": "One pixel ±1", "ALL": "All manipulations"}


def rd(name):
    with open(RES / name) as fh:
        return list(csv.DictReader(fh))


def img(name):
    p = FIG / f"{name}.png"
    if not p.exists():
        return ""
    return f'<img alt="{name}" src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}">'


def attestation_stats(att):
    out = []
    for L in ("1", "2", "4"):
        g = np.array([float(r["tvd_noisy_genuine"]) for r in att if r["layers"] == L])
        i = np.array([float(r["tvd_noisy_impostor"]) for r in att if r["layers"] == L])
        gates = [r["two_qubit_gates"] for r in att if r["layers"] == L][0]
        auc = float((g[:, None] < i[None, :]).mean())
        thr = (g.max() + i.min()) / 2
        acc = ((g < thr).sum() + (i >= thr).sum()) / (2 * len(g))
        out.append(dict(L=L, gates=gates, g=g.mean(), i=i.mean(), margin=i.min() - g.max(),
                        auc=auc, acc=100 * acc))
    return out


def main():
    S, P, A, M = rd("exp7_summary.csv"), rd("exp7_per_image.csv"), rd("exp7_attestation.csv"), \
        rd("exp7_manipulations.csv")
    allrow = [s for s in S if s["manipulation"] == "ALL"][0]
    att = attestation_stats(A)
    f = lambda k: np.mean([float(r[k]) for r in P])  # noqa: E731
    n_faces = sum(int(r["face_detected"]) for r in P)
    n_face_swaps = sum(1 for r in M if r["manipulation"] == "face_swap" and r["kind"] == "face")

    rows = "".join(
        f"<tr><td>{html.escape(LABEL[s['manipulation']])}</td><td>{s['mean_ssim_vs_published']}</td>"
        f"<td>0</td><td>{s['dpf_detector_pct']}</td><td>{s['dpf_provenance_pct']}</td>"
        f"<td>{s['qseal_s1_pct']}</td><td>{s['qseal_s2_pct']}</td><td>{s['qseal_s3_pct']}</td>"
        f"<td>{s['watermark_mean_ber']}</td></tr>" for s in S)
    arows = "".join(
        f"<tr><td>{a['L']}</td><td>{a['gates']}</td><td>{a['g']:.3f}</td><td>{a['i']:.3f}</td>"
        f"<td>{a['margin']:+.3f}</td><td>{a['auc']:.3f}</td><td>{a['acc']:.1f}</td></tr>" for a in att)
    prows = "".join(
        f"<tr><td>{r['image']}</td><td>{r['w']}×{r['h']}</td><td>{'yes' if r['face_detected'] == '1' else ''}</td>"
        f"<td>{r['wm_psnr_db']}</td><td>{r['wm_ssim']}</td><td>{r['wm_ber_clean']}</td>"
        f"<td>{r['qseal_seal_ms']}</td><td>{r['qseal_open_ms']}</td><td>{r['container_overhead_bytes']}</td>"
        f"<td>{r['detector_score_published']}</td></tr>" for r in P)

    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kodak-24 Benchmark Results</title>
<style>
:root{{--bg:#fcfcfb;--card:#ffffff;--ink:#0b0b0b;--ink2:#52514e;--rule:#e6e5e0;--accent:#2a78d6;--good:#1baf7a;--warn:#eb6834}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#1a1a19;--card:#232322;--ink:#f0efec;--ink2:#c3c2b7;--rule:#3a3936;--accent:#3987e5;--good:#199e70;--warn:#d95926}}}}
:root[data-theme="dark"]{{--bg:#1a1a19;--card:#232322;--ink:#f0efec;--ink2:#c3c2b7;--rule:#3a3936;--accent:#3987e5;--good:#199e70;--warn:#d95926}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}}
main{{max-width:1040px;margin:0 auto;padding:32px 16px 64px}} h1{{font-size:26px;margin:0 0 4px}} h2{{font-size:19px;margin:40px 0 8px;border-top:1px solid var(--rule);padding-top:24px}}
.sub{{color:var(--ink2);margin:0 0 24px}} .tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}}
.tile{{background:var(--card);border:1px solid var(--rule);border-radius:10px;padding:14px 16px}} .tile b{{display:block;font-size:28px;font-variant-numeric:tabular-nums}} .tile span{{color:var(--ink2);font-size:13px}}
.tile.good b{{color:var(--good)}} .tile.warn b{{color:var(--warn)}}
.scroll{{overflow-x:auto;background:var(--card);border:1px solid var(--rule);border-radius:10px}}
table{{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}} th,td{{padding:7px 10px;border-bottom:1px solid var(--rule);text-align:right;white-space:nowrap}}
th:first-child,td:first-child{{text-align:left}} th{{color:var(--ink2);font-weight:600;background:var(--card);position:sticky;top:0}}
tr:last-child td{{border-bottom:none}} figure{{margin:16px 0;background:#fff;border:1px solid var(--rule);border-radius:10px;padding:12px}} figure img{{width:100%;height:auto;display:block}}
figcaption{{color:#52514e;font-size:13px;margin-top:8px}} p,li{{max-width:78ch}} code{{font-size:13px}}
</style></head><body><main>
<h1>Kodak-24 Benchmark: DPF and Quantum Seal</h1>
<p class="sub">Experiment 7 · 24 lossless Kodak photographs · 11 manipulations · 264 manipulated images per defence · noisy-hardware quantum attestation on a FakeBrisbane model</p>

<div class="tiles">
<div class="tile good"><b>{allrow['qseal_s1_pct']} %</b><span>Manipulations destroyed by the quantum-seal viewer (all 3 attacker strategies, 95 % CI {allrow['qseal_ci']} %)</span></div>
<div class="tile good"><b>{allrow['dpf_provenance_pct']} %</b><span>Manipulations rejected by DPF provenance (Module 1); pixels stay usable</span></div>
<div class="tile warn"><b>{allrow['dpf_detector_pct']} %</b><span>Caught by the DPF detector trained on synthetic data, at {allrow['detector_fpr_on_authentic_pct']} % false positives on untouched photos</span></div>
<div class="tile"><b>{f('wm_psnr_db'):.1f} dB</b><span>Watermark PSNR on real photos (BER {f('wm_ber_clean'):.0f} on clean copies)</span></div>
<div class="tile"><b>{f('qseal_seal_ms'):.0f} / {f('qseal_open_ms'):.0f} ms</b><span>Seal / open time per 768×512 photo; +{f('container_overhead_bytes'):.0f} bytes</span></div>
<div class="tile"><b>{att[0]['acc']:.0f} % → {att[2]['acc']:.0f} %</b><span>Hardware attestation accuracy, 1 layer → 4 layers (noise washes out deep circuits)</span></div>
</div>

<h2>1. Design</h2>
<ul>
<li><b>Dataset.</b> Kodak Lossless True Color Image Suite (24 PNGs, 768×512 / 512×768), from a public GitHub mirror (SHA-256 of kodim01: <code>a56e27cb…</code>). {n_faces} photos contain a face confirmed by the Haar face and eye detectors; they receive a real face swap ({n_face_swaps} images). The rest receive a Poisson-blended region splice.</li>
<li><b>Flow per photo.</b> DPF <code>publish()</code> (Falcon-512 stand-in, QIM watermark, registry), then a quantum seal (Ed25519 device key, 8-qubit circuit, 4 layers). The attacker opens the public seal, applies each manipulation and tries to get it accepted.</li>
<li><b>Defences.</b> No protection; DPF detector (Module 2, trained as in Exp. 5); DPF provenance (Module 1); the quantum-seal viewer against:
  <ul>
  <li>S1: in-place ciphertext edit;</li>
  <li>S2: full re-encryption with the key recovered from the public seal and a recomputed key package;</li>
  <li>S3: re-sealing with the attacker's own key.</li>
  </ul>
  Restricted mode was also tested with an outsider key.</li>
<li><b>Quantum attestation.</b> Each photo's seal circuit (L = 1, 2, 4 layers) runs on Aer with the FakeBrisbane noise model (4,000 shots, linear layout on qubits 0–7). We compare the total-variation distance (TVD) of the counts to the genuine fingerprint and to the fingerprint of the same photo with one pixel changed.</li>
</ul>

<h2>2. Detection per manipulation</h2>
<figure>{img('fig10_kodak_detection')}<figcaption>Share of the 24 manipulated photos caught per manipulation. With no protection the share is 0 % for every manipulation.</figcaption></figure>
<div class="scroll"><table><thead><tr><th>Manipulation</th><th>SSIM vs published</th><th>None</th><th>DPF detector %</th><th>DPF provenance %</th><th>Seal S1 %</th><th>Seal S2 %</th><th>Seal S3 %</th><th>Watermark BER</th></tr></thead><tbody>{rows}</tbody></table></div>
<p>The DPF detector's score tracks the <i>photo</i>, not the edit. It scores the same untouched photo at 0, 0.5 or 1 and keeps that score after any manipulation. It was trained on the paper's synthetic 1/f images, and this is the domain gap that Section 5.2 of the manuscript anticipates. Provenance and the seal do not depend on learning. They catch every edit, including a single ±1 pixel change. The watermark survives local edits (BER ≈ 0) but not resampling or cropping (BER ≈ 0.5), so attribution of a recaptured or rescaled copy remains open.</p>

<h2>3. What the attacker sees</h2>
<figure>{img('fig11_kodak_example_face')}<figcaption>Strategy S2 on a face swap. A viewer that skips the checks shows the forged face, because a public seal lets the attacker recover the key and re-encrypt. The quantum-seal viewer destroys it: the signature check and the circuit check each fail independently ({allrow['s2_sig_fail_pct']} % and {allrow['s2_circuit_fail_pct']} % of 264).</figcaption></figure>
<figure>{img('fig11_kodak_example_splice')}<figcaption>The same flow for a hard splice.</figcaption></figure>
<p>Under S1 (blind in-place edit) even a naive viewer gets noise: mean SSIM to the forgery is {allrow['s1_naive_mean_ssim']}. In restricted mode, outsiders opened 0 of 24 seals, and the naive decode correlates with the photo at |r| ≤ {max(float(r['restricted_naive_abs_corr']) for r in P):.4f}.</p>

<h2>4. Detector behaviour on real photos</h2>
<figure>{img('fig12_kodak_detector')}<figcaption>Detector score against how visible the edit is. Scores collapse onto 0, 0.5 and 1 regardless of the manipulation.</figcaption></figure>

<h2>5. Quantum attestation on noisy hardware</h2>
<figure>{img('fig13_quantum_attestation')}<figcaption>TVD between noisy-hardware counts of the genuine circuit and two claimed fingerprints. Separation shrinks as depth (two-qubit ECR gates) grows.</figcaption></figure>
<div class="scroll"><table><thead><tr><th>Layers</th><th>ECR gates</th><th>Mean TVD genuine</th><th>Mean TVD 1-pixel impostor</th><th>Worst-case margin</th><th>AUC</th><th>Accuracy at mid-gap threshold %</th></tr></thead><tbody>{arows}</tbody></table></div>
<p>A 1-layer circuit attests perfectly on the noisy model, with a margin of {att[0]['margin']:.2f} TVD. Two layers still separate, but the margin is only {att[1]['margin']:.2f}. The default 4-layer circuit does not attest reliably (accuracy {att[2]['acc']:.0f} %). <b>Recommendation:</b> keep 4 layers for the classical check, and give the seal a separate 1-layer attestation circuit, or add error mitigation, when the circuit is to run on current hardware.</p>

<h2>6. Per-photo detail</h2>
<div class="scroll"><table><thead><tr><th>Photo</th><th>Size</th><th>Face</th><th>WM PSNR dB</th><th>WM SSIM</th><th>WM BER</th><th>Seal ms</th><th>Open ms</th><th>Overhead B</th><th>Detector score</th></tr></thead><tbody>{prows}</tbody></table></div>

<h2>7. Limits of this experiment</h2>
<ul>
<li>The manipulations are classical cheapfake operations and a Poisson face swap, not GAN or diffusion deepfakes. Provenance and seal results do not depend on how an edit was made. Detector results do, and the detector here is the synthetic-trained one from the paper.</li>
<li>The attestation uses a noise <i>model</i> of IBM Brisbane, not the device.</li>
<li>Timings come from one 2-core cloud VM, with the Falcon-512 calibration delay disabled.</li>
</ul>
<p class="sub">Sources: <code>results/exp7_summary.csv</code>, <code>exp7_manipulations.csv</code>, <code>exp7_per_image.csv</code>, <code>exp7_attestation.csv</code>. Regenerate with <code>python -m experiments.exp7_kodak_benchmark &amp;&amp; python -m experiments.exp7_report</code>.</p>
</main></body></html>"""
    (RES / "exp7_report.html").write_text(page, encoding="utf-8")

    # ------------------------------------------------------------- LaTeX
    tex_rows = "\n".join(
        f"{LABEL[s['manipulation']].replace('%', chr(92) + '%').replace('σ', '$\\sigma$').replace('±', '$\\pm$').replace('×', '$\\times$')} & "
        f"{s['mean_ssim_vs_published']} & {s['dpf_detector_pct']} & {s['dpf_provenance_pct']} & "
        f"{min(float(s['qseal_s1_pct']), float(s['qseal_s2_pct']), float(s['qseal_s3_pct'])):.1f} & "
        f"{s['watermark_mean_ber']} \\\\" for s in S)
    att_rows = "\n".join(f"{a['L']} & {a['gates']} & {a['g']:.3f} & {a['i']:.3f} & {a['margin']:+.3f} & {a['acc']:.1f} \\\\"
                         for a in att)
    (ROOT / "paper" / "dpf-addendum" / "exp7_section.tex").write_text(f"""% Auto-generated by experiments/exp7_report.py
\\subsection{{Experiment 7: Kodak-24 benchmark and quantum seal}}\\label{{sec:exp7}}

\\begin{{table}}[!ht]\\centering
\\caption{{Manipulations caught on Kodak-24 ($n=24$ per row, 264 in all). Detector: Module~2
trained on synthetic data ({allrow['detector_fpr_on_authentic_pct']}\\,\\% false positives on the untouched photos).
Seal: share destroyed by the quantum-seal viewer under all three attacker strategies.}}\\label{{tab:exp7}}
\\small
\\begin{{tabular}}{{l r r r r r}}
\\toprule
Manipulation & SSIM & Detector (\\%) & Provenance (\\%) & Seal (\\%) & WM BER \\\\
\\midrule
{tex_rows}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\begin{{table}}[!ht]\\centering
\\caption{{Quantum attestation on a FakeBrisbane noise model (24 photos, 4{{,}}000 shots).}}\\label{{tab:exp7att}}
\\small
\\begin{{tabular}}{{r r r r r r}}
\\toprule
Layers & ECR gates & TVD genuine & TVD impostor & Margin & Accuracy (\\%) \\\\
\\midrule
{att_rows}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""", encoding="utf-8")
    print("wrote", RES / "exp7_report.html")


if __name__ == "__main__":
    main()
