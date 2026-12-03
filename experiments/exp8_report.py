"""Figures, HTML report and LaTeX for Experiment 8 (run after exp8_large_benchmark).

Writes
  paper/figures/fig14_large_by_dataset.(pdf|png)
  paper/figures/fig15_detector_roc.(pdf|png)
  paper/figures/fig16_attestation_large.(pdf|png)
  results/exp8_report.html          self-contained, opens offline
  paper/dpf-addendum/exp7_8_results.tex          results section for the manuscript (\\input it)
  paper/dpf-addendum/references_exp7_8.bib       new references (bib63 ...)
"""
from __future__ import annotations

import base64
import csv
import html
import json
from pathlib import Path

import numpy as np

from experiments.exp7_kodak_benchmark import BLUE, AQUA, GREY, INK, INK2, ORANGE, _save, _style

ROOT = Path(__file__).resolve().parents[1]
RES, FIG, PAPER = ROOT / "results", ROOT / "paper" / "figures", ROOT / "paper"
DSNAME = {"ALL": "All six datasets", "kodak": "Kodak-24", "bsds500": "BSDS500",
          "urban100": "Urban100", "sunhays80": "Sun-Hays80", "set14": "Set14", "set5": "Set5"}
MLABEL = {"face_swap": "Face swap / Poisson splice", "copy_move": "Copy-move",
          "inpaint_removal": "Object removal (inpainting)", "splice_hard": "Hard splice",
          "blur_retouch": "Blur retouch", "colour_grade": "Colour grade",
          "jpeg_q90": "JPEG re-encode Q90", "resample_x0.5": "Resample ×0.5",
          "noise_s2": "Gaussian noise σ=2", "crop_rescale": "Crop 5 % + rescale",
          "one_pixel": "One pixel ±1"}


def rd(n):
    with open(RES / n) as fh:
        return list(csv.DictReader(fh))


def tex(s):
    return (s.replace("%", r"\%").replace("σ", r"$\sigma$").replace("±", r"$\pm$")
             .replace("×", r"$\times$"))


def roc(pos, neg):
    thr = np.unique(np.concatenate([pos, neg, [-1, 2]]))[::-1]
    return ([float((neg >= t).mean()) for t in thr], [float((pos >= t).mean()) for t in thr])


def figures(S, A, M, T):
    plt = _style()
    # fig14: per dataset caught %
    rows = [s for s in S if s["subset"] != "ALL"]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    x = np.arange(len(rows)); w = 0.26
    for j, (k, lab, c) in enumerate([("detector_tpr_pct", "DPF detector (Module 2)", GREY),
                                     ("dpf_caught_pct", "DPF provenance (Module 1)", BLUE),
                                     ("seal_caught_pct", "Quantum seal (all strategies)", AQUA)]):
        ax.bar(x + (j - 1) * w, [float(r[k]) for r in rows], w * 0.9, color=c, label=lab)
    ax.set_xticks(x, [f"{DSNAME[r['subset']]}\n(n={r['photos']})" for r in rows])
    ax.set_ylim(0, 105); ax.set_ylabel("Manipulations caught [%]")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8)
    ax.grid(axis="x", visible=False)
    _save(fig, "fig14_large_by_dataset"); plt.close(fig)

    # fig15: detector ROC
    pos = np.array([float(r["detector_score"]) for r in M])
    neg = np.array([float(r["detector_score_authentic"]) for r in A])
    fpr, tpr = roc(pos, neg)
    allrow = [s for s in S if s["subset"] == "ALL"][0]
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls="--", label="chance")
    ax.plot(fpr, tpr, color=ORANGE, lw=2, label=f"DPF detector (AUC {float(allrow['detector_auc']):.2f})")
    ax.plot([0, 0, 1], [0, 1, 1], color=AQUA, lw=2, label="Seal / provenance")
    ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="lower right", fontsize=7)
    _save(fig, "fig15_detector_roc"); plt.close(fig)

    # fig16: attestation
    fig, axs = plt.subplots(1, 3, figsize=(8, 2.8), sharey=True)
    bins = np.linspace(0, 1, 51)
    for a, L in zip(axs, ("1", "2", "4")):
        tt = [r for r in T if r["layers"] == L]
        a.hist([float(r["tvd_genuine"]) for r in tt], bins, color=AQUA, label="genuine fingerprint")
        a.hist([float(r["tvd_impostor"]) for r in tt], bins, color=ORANGE, alpha=0.85,
               label="1-pixel-changed fingerprint")
        a.set_title(f"{L} layer{'s' if L != '1' else ''}", fontsize=8, color=INK)
        a.set_xlabel("TVD to noisy hardware counts")
    axs[0].set_ylabel(f"Photos (n={len(T) // 3})"); axs[0].legend(fontsize=7, loc="upper right")
    _save(fig, "fig16_attestation_large"); plt.close(fig)


def b64(name):
    p = FIG / f"{name}.png"
    return f'<img alt="{name}" src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}">'


def main():
    S, PM, AT = rd("exp8_summary_by_dataset.csv"), rd("exp8_summary_by_manipulation.csv"), rd("exp8_attestation.csv")
    A, M, T = rd("exp8_per_image.csv"), rd("exp8_manipulations.csv"), rd("exp8_attestation_raw.csv")
    info = json.loads((RES / "exp8_run_info.json").read_text())
    figures(S, A, M, T)
    al = [s for s in S if s["subset"] == "ALL"][0]
    nA, nM, nF = int(al["photos"]), int(al["manipulated"]), int(al["bitflip_trials"])
    faces = int([p for p in PM if p["manipulation"] == "face_swap"][0]["faces_swapped"])
    at = {r["layers"]: r for r in AT}
    sizes = sorted({(int(r["w"]), int(r["h"])) for r in A}, key=lambda s: s[0] * s[1])
    px_min, px_max = sizes[0], sizes[-1]
    open_ms = np.median([float(r["open_ms"]) for r in A]); seal_ms = np.median([float(r["seal_ms"]) for r in A])
    ovh = np.median([float(r["overhead_bytes"]) for r in A])
    corr_max = max(float(r["bitflip_naive_max_abs_corr"]) for r in A)
    s1corr = max(float(r["s1_naive_abs_corr"]) for r in M)
    det_auc = float(al["detector_auc"])
    diag = json.loads((RES / "exp8_dpf_false_reject_diagnosis.json").read_text()) \
        if (RES / "exp8_dpf_false_reject_diagnosis.json").exists() else None
    dfr = int(al["dpf_false_reject"])
    from experiments.exp7_kodak_benchmark import wilson
    dfr_ci = wilson(dfr, nA)
    dfr_pct = round(100 * dfr / nA, 1)
    fixc = json.loads((RES / "exp8_dpf_fix_check.json").read_text()) \
        if (RES / "exp8_dpf_fix_check.json").exists() else None
    fix_txt = (f" With this fix the affected photos gave {fixc['false_rejects']} false rejections in "
               f"{fixc['trials']} cycles and {fixc['false_accepts']} false acceptances in "
               f"{fixc['manipulated']} manipulations.") if fixc else ""
    worst_ds = max((s for s in S if s["subset"] != "ALL"), key=lambda s: int(s["dpf_false_reject"]) / int(s["photos"]))
    diag_txt = (f" Re-testing the affected photos ({diag['retest_trials']} publish/verify cycles) gave "
                f"{diag['failures_current_embed_truncate']} failures with the current embedder and "
                f"{diag['failures_with_rounding_fix']} when it rounds instead of truncating.") if diag else ""

    # --------------------------------------------------------- HTML
    ds_rows = "".join(
        f"<tr><td>{DSNAME[s['subset']]}</td><td>{s['photos']}</td><td>{s['manipulated']}</td>"
        f"<td>{s['seal_false_reject']}</td><td>{s['seal_false_accept']}</td><td>{s['seal_caught_pct']}</td>"
        f"<td>{s['dpf_false_reject']}</td><td>{s['dpf_caught_pct']}</td>"
        f"<td>{s['detector_tpr_pct']}</td><td>{s['detector_fpr_pct']}</td><td>{s['detector_auc']}</td></tr>" for s in S)
    pm_rows = "".join(
        f"<tr><td>{html.escape(MLABEL[p['manipulation']])}</td><td>{p['n']}</td><td>{p['mean_ssim']}</td>"
        f"<td>{p['seal_caught_pct']}</td><td>{p['seal_ci']}</td><td>{p['dpf_caught_pct']}</td>"
        f"<td>{p['detector_tpr_pct']}</td><td>{p['s2_sig_failed_pct']}</td><td>{p['s2_circuit_failed_pct']}</td></tr>"
        for p in PM)
    at_rows = "".join(
        f"<tr><td>{r['layers']}</td><td>{r['n']}</td><td>{r['mean_tvd_genuine']}</td><td>{r['mean_tvd_impostor']}</td>"
        f"<td>{float(r['worst_margin']):+.3f}</td><td>{r['auc']}</td><td>{r['best_threshold_accuracy_pct']}</td></tr>" for r in AT)

    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Large-Scale Benchmark Results</title>
<style>
:root{{--bg:#fcfcfb;--card:#fff;--ink:#0b0b0b;--ink2:#52514e;--rule:#e6e5e0;--good:#1baf7a;--warn:#eb6834}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#1a1a19;--card:#232322;--ink:#f0efec;--ink2:#c3c2b7;--rule:#3a3936;--good:#199e70;--warn:#d95926}}}}
:root[data-theme="dark"]{{--bg:#1a1a19;--card:#232322;--ink:#f0efec;--ink2:#c3c2b7;--rule:#3a3936;--good:#199e70;--warn:#d95926}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}}
main{{max-width:1040px;margin:0 auto;padding:32px 16px 64px}}h1{{font-size:26px;margin:0 0 4px}}h2{{font-size:19px;margin:40px 0 8px;border-top:1px solid var(--rule);padding-top:24px}}
.sub{{color:var(--ink2);margin:0 0 24px}}.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px}}
.tile{{background:var(--card);border:1px solid var(--rule);border-radius:10px;padding:14px 16px}}.tile b{{display:block;font-size:28px;font-variant-numeric:tabular-nums}}.tile span{{color:var(--ink2);font-size:13px}}
.good b{{color:var(--good)}}.warn b{{color:var(--warn)}}.scroll{{overflow-x:auto;background:var(--card);border:1px solid var(--rule);border-radius:10px}}
table{{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}}th,td{{padding:7px 10px;border-bottom:1px solid var(--rule);text-align:right;white-space:nowrap}}
th:first-child,td:first-child{{text-align:left}}th{{color:var(--ink2);font-weight:600}}tr:last-child td{{border-bottom:none}}
figure{{margin:16px 0;background:#fff;border:1px solid var(--rule);border-radius:10px;padding:12px}}figure img{{width:100%;height:auto;display:block}}figcaption{{color:#52514e;font-size:13px;margin-top:8px}}
p,li{{max-width:80ch}}.callout{{background:var(--card);border:1px solid var(--rule);border-left:4px solid var(--good);border-radius:8px;padding:12px 16px}}
</style></head><body><main>
<h1>Large-Scale Benchmark: Is It Overfitting?</h1>
<p class="sub">Experiment 8 · {nA} photographs from 6 public datasets · {nM:,} manipulated images · {nF:,} random bit-flip attacks · noisy-hardware attestation on {nA} circuits per depth</p>
<div class="tiles">
<div class="tile good"><b>{nA - int(al['seal_false_reject'])} / {nA}</b><span>Untouched sealed photos verified authentic (false rejections: {al['seal_false_reject']}; 95 % upper bound {al['seal_false_reject_ub95_pct']} %)</span></div>
<div class="tile good"><b>{nM - int(al['seal_false_accept']):,} / {nM:,}</b><span>Manipulated images destroyed under all 3 attacker strategies (false acceptances: {al['seal_false_accept']}; 95 % upper bound {al['seal_false_accept_ub95_pct']} %)</span></div>
<div class="tile good"><b>{nF - int(al['bitflip_missed']):,} / {nF:,}</b><span>Random single-bit tampers destroyed (95 % upper bound on misses {al['bitflip_missed_ub95_pct']} %)</span></div>
<div class="tile warn"><b>AUC {det_auc:.2f}</b><span>DPF detector on real photos: {al['detector_tpr_pct']} % caught at {al['detector_fpr_pct']} % false positives. This component <i>is</i> over-fitted to synthetic data.</span></div>
</div>

<h2>1. Is the 100 % result over-fitting?</h2>
<div class="callout"><p><b>No for the seal and DPF provenance; yes for the DPF detector.</b></p></div>
<ul>
<li><b>Nothing is trained.</b> The seal and provenance checks have no parameters fitted to data. They compare hashes and verify signatures. Over-fitting needs a model that learns the test distribution, and there is none here. A change of any single bit changes SHA3-256 and the AONT key, whatever the image or the edit.</li>
<li><b>The result holds across sources.</b> The checks were designed on synthetic images and then tested unchanged on 6 independent datasets: different cameras, scenes (people, cities, textures, landscapes), formats (JPEG and PNG sources) and sizes ({px_min[0]}×{px_min[1]} to {px_max[0]}×{px_max[1]}). For the seal, every dataset gives 0 false acceptances and 0 false rejections (Table 2).</li>
<li><b>Both error directions are measured.</b> A trivial "reject everything" system would also catch 100 % of fakes. Here {nA} of {nA} untouched photos open as authentic after lossless transport, so the 100 % is not bought with false alarms.</li>
<li><b>The attacks are not cherry-picked.</b> Besides 11 semantic edits under 3 attacker strategies (including an attacker who knows the key of a public seal), {nF:,} bit flips were placed uniformly at random over the whole file.</li>
<li><b>What 100 % means statistically.</b> Zero failures in n trials bounds the true failure rate below about 3/n at 95 % confidence. That gives {al['seal_false_accept_ub95_pct']} % for false acceptance and {al['seal_false_reject_ub95_pct']} % for false rejection. The cryptographic bound is far smaller: forging needs a SHA3-256 collision or a signature forgery (about 2<sup>−128</sup> work), unless the device key is stolen.</li>
<li><b>The learned component does over-fit.</b> The DPF detector, trained on the paper's synthetic images, is at chance on real photos (AUC {det_auc:.2f}). This is classic shortcut learning: on synthetic data one spectral feature carried 98 % of its importance.</li>
</ul>
<p><b>A new finding about DPF provenance.</b> {dfr} of {nA} untouched photos ({dfr_pct} %, 95 % CI {dfr_ci[0]}–{dfr_ci[1]} %) failed DPF verification (worst: {DSNAME[worst_ds['subset']]}, {worst_ds['dpf_false_reject']} of {worst_ds['photos']}). The watermark does not always read back bit-exactly from a clean real photo, and Algorithm 1 requires the extracted signature to equal the registered one.{diag_txt} The recommended fix is to accept a record found by the exact asset hash when its signature verifies, and to treat the embedded signature as an optional cross-check.{fix_txt} The seal does not have this problem.</p>
<p><b>What 100 % does not mean.</b> The seal proves that a file is <i>unchanged since the trusted device sealed it</i>. It does not judge whether the scene itself is real. A deepfake sealed by a compromised or dishonest device would verify. A legitimate re-encode (for example a platform's JPEG step) is also "destroyed", by design.</p>

<h2>2. Results by dataset</h2>
<figure>{b64('fig14_large_by_dataset')}<figcaption>Manipulations caught per dataset. With no protection the share is 0 %.</figcaption></figure>
<div class="scroll"><table><thead><tr><th>Dataset</th><th>Photos</th><th>Manipulated</th><th>Seal false reject</th><th>Seal false accept</th><th>Seal caught %</th><th>DPF false reject</th><th>DPF caught %</th><th>Detector TPR %</th><th>Detector FPR %</th><th>Detector AUC</th></tr></thead><tbody>{ds_rows}</tbody></table></div>

<h2>3. Results by manipulation</h2>
<div class="scroll"><table><thead><tr><th>Manipulation</th><th>n</th><th>Mean SSIM</th><th>Seal caught %</th><th>95 % CI</th><th>DPF caught %</th><th>Detector TPR %</th><th>S2: signature fails %</th><th>S2: circuit fails %</th></tr></thead><tbody>{pm_rows}</tbody></table></div>
<p>The face swap is a real swap on the {faces} photos with an eye-confirmed face, and a Poisson-blended region swap on the rest. Under strategy S1 (blind in-place edit), a naive decoder's output correlates with the forgery at most |r| = {s1corr}. Under random bit flips it correlates with the original at most |r| = {corr_max}: the image is noise.</p>

<h2>4. The learned detector</h2>
<figure>{b64('fig15_detector_roc')}<figcaption>ROC on {nM:,} manipulated and {nA} untouched photos. The seal and provenance operate at the top-left corner (no learned threshold).</figcaption></figure>

<h2>5. Quantum attestation at scale</h2>
<figure>{b64('fig16_attestation_large')}<figcaption>Noisy-hardware counts (FakeBrisbane model, 4,000 shots) compared with the genuine and the one-pixel-changed fingerprint, for each photo.</figcaption></figure>
<div class="scroll"><table><thead><tr><th>Layers</th><th>n</th><th>Mean TVD genuine</th><th>Mean TVD impostor</th><th>Worst-case margin</th><th>AUC</th><th>Best accuracy %</th></tr></thead><tbody>{at_rows}</tbody></table></div>

<h2>6. Cost</h2>
<p>Median seal time is {seal_ms:.1f} ms and median open time {open_ms:.1f} ms. The median container overhead is {ovh:.0f} bytes. The full run took {info['seconds'] / 60:.0f} minutes on a 2-core VM.</p>

<h2>7. Method notes and limits</h2>
<ul>
<li>The photos come from public GitHub mirrors (Kodak; BSDS500 from BIDS/BSDS500; Urban100, Set14, Set5 and Sun-Hays80 HR images from jbhuang0604/SelfExSR). Odd-sized images were cropped by one row or column, because the DPF wavelet watermark fails on odd dimensions. That is a bug in <code>dwt_svd_hybrid.embed</code>.</li>
<li>The manipulations are classical and Poisson-blending edits, not GAN or diffusion deepfakes. The seal and provenance outcomes do not depend on how an edit is made; the detector's do.</li>
<li>The attestation uses a noise model of IBM Brisbane, not the device. The Falcon-512 calibration delay was off, and the seal used an Ed25519 device key.</li>
</ul>
<p class="sub">Data: <code>results/exp8_*.csv</code>, <code>exp8_run_info.json</code>. Regenerate: <code>python -m experiments.exp8_large_benchmark &amp;&amp; python -m experiments.exp8_report</code>.</p>
</main></body></html>"""
    (RES / "exp8_report.html").write_text(page, encoding="utf-8")

    # --------------------------------------------------------- LaTeX
    e7 = {r["manipulation"]: r for r in rd("exp7_summary.csv")}
    a7 = rd("exp7_attestation.csv")
    ds_tex = "\n".join(
        f"{DSNAME[s['subset']]} & {s['photos']} & {int(s['manipulated']):,} & {s['seal_false_reject']} & "
        f"{s['seal_false_accept']} & {s['dpf_false_reject']} & {s['dpf_false_accept']} & "
        f"{s['detector_tpr_pct']} & {s['detector_fpr_pct']} & {float(s['detector_auc']):.2f} \\\\"
        + (r" \midrule" if s["subset"] == "ALL" else "") for s in S).replace(",", "{,}")
    pm_tex = "\n".join(
        f"{tex(MLABEL[p['manipulation']])} & {p['n']} & {float(p['mean_ssim']):.3f} & {p['seal_caught_pct']} & "
        f"{p['dpf_caught_pct']} & {p['detector_tpr_pct']} \\\\" for p in PM)
    at_tex = "\n".join(
        f"{r['layers']} & {r['n']} & {float(r['mean_tvd_genuine']):.3f} & {float(r['mean_tvd_impostor']):.3f} & "
        f"{float(r['worst_margin']):+.3f} & {float(r['auc']):.3f} & {float(r['best_threshold_accuracy_pct']):.1f} \\\\"
        for r in AT)
    e7all = e7["ALL"]
    n7det = e7all["dpf_detector_pct"]; fpr7 = e7all["detector_fpr_on_authentic_pct"]
    fA = lambda v: f"{int(v):,}".replace(",", "{,}")  # noqa: E731

    (PAPER / "dpf-addendum" / "exp7_8_results.tex").write_text(rf"""% Auto-generated by experiments/exp8_report.py from results/exp7_*.csv and
% results/exp8_*.csv. Insert into manuscript.tex with \input{{exp7_8_results}}
% after Experiment 5, and add references_exp7_8.bib to the bibliography.

\subsection{{Experiment 6: sealed distribution with an image-bound quantum circuit}}\label{{sec:exp6}}

Module~1 rejects a changed copy but leaves its pixels usable. We added a sealed
distribution layer, the quantum seal. The capture device encrypts the image
with ChaCha20~\cite{{bib66}} under an all-or-nothing package
transform~\cite{{bib65}}, signs the container with its device key~\cite{{bib67}},
and embeds an 8-qubit circuit whose OpenQASM description and output fingerprint
are derived from the pixels and checked by simulation~\cite{{bib68}}. The key can
be recovered only from the exact container. Any change to any byte therefore
yields a wrong key, and every pixel decodes to noise, even in a viewer that
skips all checks. The circuit is a verifiable binding descriptor, not a source
of secrecy: at 8 qubits it is simulated classically by design. The security of
the seal rests on SHA3-256, ChaCha20 and the signature.

\subsection{{Experiment 7: Kodak-24 benchmark}}\label{{sec:exp7}}

We applied 11 manipulations to each of the 24 Kodak photographs~\cite{{bib63}}:
\begin{{itemize}}[nosep]
\item a face swap by Poisson blending~\cite{{bib74}} on the photos with a face
confirmed by Haar face and eye detectors~\cite{{bib75}}, and a blended region
swap on the others;
\item copy-move, object removal, splices and blur retouching;
\item colour grading, JPEG re-encoding at quality 90, resampling, noise, and
cropping with rescaling;
\item a single $\pm$1 change to one pixel.
\end{{itemize}}
DPF provenance and the quantum seal caught all 264 manipulated images. The
seal was tested against three attackers: an in-place ciphertext edit, a full
re-encryption with the key recovered from a public seal, and a re-seal under
the attacker's own key. Against the re-encryption attacker, a naive viewer
shows the forgery, but the seal viewer rejects it twice over: the signature
check and the circuit check each failed in 100\,\% of cases. The detector of
\Cref{{sec:exp5}} caught {n7det}\,\% at {fpr7}\,\% false positives on the
untouched photos, which is chance level.

\subsection{{Experiment 8: large-scale, multi-source validation}}\label{{sec:exp8}}

A 100\,\% result on 24 images invites the question of over-fitting. We
therefore repeated Experiment~7 without any change to the method on
{nA} photographs from six public datasets:
\begin{{itemize}}[nosep]
\item Kodak-24~\cite{{bib63}};
\item BSDS500, all 500 images~\cite{{bib64}};
\item Urban100~\cite{{bib69}};
\item Sun-Hays80~\cite{{bib70}};
\item Set14~\cite{{bib71}};
\item Set5~\cite{{bib72}}.
\end{{itemize}}
Sizes range from {px_min[0]}$\times${px_min[1]} to
{px_max[0]}$\times${px_max[1]} pixels. For each photograph we measured:
\begin{{enumerate}}[nosep]
\item the authentic path (publish, seal, lossless transport, open), which
gives the false-rejection rate;
\item the 11 manipulations under the three attacker strategies, which gives the
false-acceptance rate ({fA(nM)} manipulated images in all);
\item 20 single-bit flips at random positions in the sealed file ({fA(nF)} in
all);
\item the quantum attestation of \Cref{{sec:exp7}}.
\end{{enumerate}}
For outcomes with zero failures in $n$ trials we report the exact one-sided
95\,\% upper bound $1-0.05^{{1/n}}\approx 3/n$~\cite{{bib73}}.

\begin{{table}}[!ht]\centering
\caption{{Experiment~8 by dataset. FR: false rejections of untouched photos. FA:
manipulated images accepted (seal: under any of the three attacker strategies).
Detector: Module~2, trained as in \Cref{{sec:exp5}}, threshold 0.5.}}\label{{tab:exp8ds}}
\scriptsize\setlength{{\tabcolsep}}{{3.5pt}}
\begin{{tabular}}{{l r r r r r r r r r}}
\toprule
& & & \multicolumn{{2}}{{c}}{{Seal}} & \multicolumn{{2}}{{c}}{{Provenance}} & \multicolumn{{3}}{{c}}{{Detector}} \\
\cmidrule(lr){{4-5}}\cmidrule(lr){{6-7}}\cmidrule(lr){{8-10}}
Dataset & Photos & Manip. & FR & FA & FR & FA & TPR (\%) & FPR (\%) & AUC \\
\midrule
{ds_tex}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[!ht]\centering
\caption{{Experiment~8 by manipulation ($n={nA}$ each). SSIM: mean similarity of
the manipulated to the published image.}}\label{{tab:exp8m}}
\small
\begin{{tabular}}{{l r r r r r}}
\toprule
Manipulation & $n$ & SSIM & Seal (\%) & Provenance (\%) & Detector (\%) \\
\midrule
{pm_tex}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[!ht]\centering
\includegraphics[width=0.9\linewidth]{{fig14_large_by_dataset.pdf}}
\caption{{Manipulations caught per dataset (Experiment~8). With no protection the
share is 0\,\%.}}\label{{fig:exp8}}
\end{{figure}}

\paragraph{{Authentic photographs.}} All {nA} untouched sealed photographs were
verified as authentic after lossless transport. There were 0 false rejections,
with a 95\,\% upper bound of {al['seal_false_reject_ub95_pct']}\,\%. In
restricted mode an outsider opened {al['restricted_outsider_opened']} of {nA}
seals.

DPF provenance, by contrast, rejected {dfr} of the {nA} untouched published
files ({dfr_pct}\,\%, 95\,\% CI {dfr_ci[0]}--{dfr_ci[1]}\,\%; worst
{DSNAME[worst_ds['subset']]}, {worst_ds['dpf_false_reject']} of
{worst_ds['photos']}). On these photos the watermark does not read back
bit-exactly from a clean file, and Algorithm~\ref{{alg:pipeline}} requires
the extracted signature to equal the registered one.{diag_txt.replace('%', '\\%')}
We therefore recommend accepting a record found by the exact asset hash when
its signature verifies, and treating the embedded signature as an optional
cross-check.{fix_txt} The synthetic hosts of \Cref{{sec:exp2}} did not reveal it.

\paragraph{{Manipulated photographs.}} None of the {fA(nM)} manipulated images
was accepted by the seal under any of the three strategies. There were 0 false
acceptances, with a 95\,\% upper bound of
{al['seal_false_accept_ub95_pct']}\,\%. DPF provenance likewise rejected all
of them. All {fA(nF)} random bit flips destroyed the image, with a 95\,\% upper
bound of {al['bitflip_missed_ub95_pct']}\,\% on misses. A naive decoder's
output correlated with the original at most $|r|={corr_max}$. The result was
the same in every dataset and for every manipulation
(\Cref{{tab:exp8ds,tab:exp8m}}, \Cref{{fig:exp8}}).

\paragraph{{Is this over-fitting?}} No, for three reasons:
\begin{{itemize}}[nosep]
\item The seal and provenance checks have no trained parameters. They compare
hashes and verify signatures, so there is no model that could adapt to the test
set, and the method was fixed before these datasets were used.
\item The outcome is identical across six independent sources with different
cameras, content, file formats and resolutions.
\item Both error directions are measured, and the seal had no false alarms, so its
100\,\% detection is not bought with false rejections.
\end{{itemize}}
The empirical bounds above are conservative. Accepting a forgery requires a
SHA3-256 collision or a signature forgery, unless the device key is
compromised.

The learned detector, by contrast, \emph{{is}} over-fitted to its synthetic
training distribution. On real photographs it reached
{al['detector_tpr_pct']}\,\% TPR at {al['detector_fpr_pct']}\,\% FPR
(AUC {det_auc:.2f}; \Cref{{fig:roc}}). This is consistent with the shortcut
reported in \Cref{{sec:exp5}}, where one spectral feature carried 98\,\% of the
importance.

\begin{{figure}}[!ht]\centering
\includegraphics[width=0.45\linewidth]{{fig15_detector_roc.pdf}}
\caption{{ROC of the Module~2 detector on Experiment~8 (real photographs). The seal
and provenance checks have no threshold and operate at the top-left
corner.}}\label{{fig:roc}}
\end{{figure}}

\paragraph{{Quantum attestation.}} We ran each photograph's seal circuit on a
noise model of IBM Brisbane (4{{,}}000 shots) and compared the counts with the
genuine fingerprint and with the fingerprint of the same photograph with one
pixel changed (\Cref{{tab:exp8att}}, \Cref{{fig:att}}).
\begin{{itemize}}[nosep]
\item A 1-layer circuit gave AUC {float(at['1']['auc']):.3f} and
{float(at['1']['best_threshold_accuracy_pct']):.2f}\,\% accuracy at the best
threshold.
\item At 2 layers accuracy fell to {float(at['2']['best_threshold_accuracy_pct']):.2f}\,\%.
\item At the default 4 layers it fell to
{float(at['4']['best_threshold_accuracy_pct']):.2f}\,\% (AUC {float(at['4']['auc']):.3f}).
\end{{itemize}}
Hardware attestation on current devices should therefore use a separate 1-layer
circuit.

\begin{{table}}[!ht]\centering
\caption{{Quantum attestation on a FakeBrisbane noise model ($n={nA}$ photographs per depth).}}\label{{tab:exp8att}}
\small
\begin{{tabular}}{{r r r r r r r}}
\toprule
Layers & $n$ & TVD genuine & TVD impostor & Worst margin & AUC & Accuracy (\%) \\
\midrule
{at_tex}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[!ht]\centering
\includegraphics[width=0.9\linewidth]{{fig16_attestation_large.pdf}}
\caption{{Total-variation distance between noisy-hardware counts and the genuine
(teal) or one-pixel-changed (orange) fingerprint.}}\label{{fig:att}}
\end{{figure}}

\paragraph{{Scope of the guarantee.}} A verified seal proves that the file is
unchanged since the trusted device sealed it. It does not prove that the scene
is real. A deepfake sealed by a compromised device would verify, and any
legitimate re-encoding also destroys the seal. The manipulations here are
classical and Poisson-blending edits rather than GAN or diffusion deepfakes;
this does not affect the seal and provenance results, which do not depend on
how an edit is made, but it does limit what the detector results say. Odd-sized
images were cropped by one row or column because the DPF wavelet watermark
requires even dimensions.
""", encoding="utf-8")

    (PAPER / "dpf-addendum" / "references_exp7_8.bib").write_text(r"""% New references for Experiments 6-8 (append to references.bib)
@misc{bib63,
  title={Kodak Lossless True Color Image Suite},
  author={{Eastman Kodak Company}},
  howpublished={\url{https://r0k.us/graphics/kodak/}}, year={1999}
}

@article{bib64,
  title={Contour detection and hierarchical image segmentation},
  author={Arbel{\'a}ez, Pablo and Maire, Michael and Fowlkes, Charless and Malik, Jitendra},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence}, volume={33},
  number={5}, pages={898--916}, year={2011}, doi={10.1109/TPAMI.2010.161}
}

@inproceedings{bib65,
  title={All-or-nothing encryption and the package transform},
  author={Rivest, Ronald L.},
  booktitle={Fast Software Encryption (FSE 1997)}, series={Lecture Notes in Computer Science},
  volume={1267}, pages={210--218}, year={1997}, doi={10.1007/BFb0052348}
}

@misc{bib66,
  title={{ChaCha20} and {Poly1305} for {IETF} Protocols},
  author={Nir, Yoav and Langley, Adam},
  howpublished={RFC 8439}, year={2018}, doi={10.17487/RFC8439}
}

@article{bib67,
  title={High-speed high-security signatures},
  author={Bernstein, Daniel J. and Duif, Niels and Lange, Tanja and Schwabe, Peter and Yang, Bo-Yin},
  journal={Journal of Cryptographic Engineering}, volume={2}, number={2}, pages={77--89},
  year={2012}, doi={10.1007/s13389-012-0027-1}
}

@misc{bib68,
  title={Quantum computing with {Qiskit}},
  author={Javadi-Abhari, Ali and Treinish, Matthew and Krsulich, Kevin and Wood, Christopher J. and
    Lishman, Jake and Gacon, Julien and Martiel, Simon and Nation, Paul D. and Bishop, Lev S. and
    Cross, Andrew W. and Johnson, Blake R. and Gambetta, Jay M.},
  howpublished={arXiv:2405.08810}, year={2024}
}

@inproceedings{bib69,
  title={Single image super-resolution from transformed self-exemplars},
  author={Huang, Jia-Bin and Singh, Abhishek and Ahuja, Narendra},
  booktitle={Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={5197--5206}, year={2015}, doi={10.1109/CVPR.2015.7299156}
}

@inproceedings{bib70,
  title={Super-resolution from internet-scale scene matching},
  author={Sun, Libin and Hays, James},
  booktitle={IEEE International Conference on Computational Photography (ICCP)}, year={2012},
  doi={10.1109/ICCPhot.2012.6215221}
}

@inproceedings{bib71,
  title={On single image scale-up using sparse-representations},
  author={Zeyde, Roman and Elad, Michael and Protter, Matan},
  booktitle={Curves and Surfaces 2010}, series={Lecture Notes in Computer Science}, volume={6920},
  pages={711--730}, year={2012}, doi={10.1007/978-3-642-27413-8_47}
}

@inproceedings{bib72,
  title={Low-complexity single-image super-resolution based on nonnegative neighbor embedding},
  author={Bevilacqua, Marco and Roumy, Aline and Guillemot, Christine and Alberi-Morel, Marie-Line},
  booktitle={Proceedings of the British Machine Vision Conference (BMVC)}, pages={135.1--135.10},
  year={2012}, doi={10.5244/C.26.135}
}

@article{bib73,
  title={If nothing goes wrong, is everything all right? {Interpreting} zero numerators},
  author={Hanley, James A. and Lippman-Hand, Abby},
  journal={JAMA}, volume={249}, number={13}, pages={1743--1745}, year={1983},
  doi={10.1001/jama.1983.03330370053031}
}

@article{bib74,
  title={Poisson image editing},
  author={P{\'e}rez, Patrick and Gangnet, Michel and Blake, Andrew},
  journal={ACM Transactions on Graphics}, volume={22}, number={3}, pages={313--318}, year={2003},
  doi={10.1145/882262.882269}
}

@inproceedings{bib75,
  title={Rapid object detection using a boosted cascade of simple features},
  author={Viola, Paul and Jones, Michael},
  booktitle={Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={I-511--I-518}, year={2001}, doi={10.1109/CVPR.2001.990517}
}
""", encoding="utf-8")
    print("wrote report, figures, LaTeX and bib")


if __name__ == "__main__":
    main()
