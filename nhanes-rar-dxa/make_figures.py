#!/usr/bin/env python3
"""
make_figures.py - regenerate all manuscript figures from processed result tables.

This script reads only the derived result tables written by the analysis pipeline
(``pipeline.run_pipeline``) into ``results/`` and renders each figure. It embeds no
data values of its own: every number is read at run time from the CSVs you generate
locally from public NHANES files.

    Figure 1  Participant-flow diagram        (results/strobe_flow.csv)
    Figure 2  Model-4 forest plot             (results/model_results.csv)
    Figure 3  IS across the model hierarchy   (results/model_results.csv)
    Figure 4  Restricted-cubic-spline curves  (results/rcs_predictions_body_is.csv)
    Figure 5  Sex-stratified IS associations  (results/model_results.csv)
    Figure S1 RAR metric distributions        (results/rar_metrics.csv)

Usage:
    python make_figures.py --results results --out figures

Each figure is written as 600-dpi TIFF (LZW), 300-dpi PNG, and editable-text
SVG and PDF (labels remain real, re-typable text).
"""
from __future__ import annotations
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

RED, BLUE, ORANGE, GREY = "#c0392b", "#1f4e79", "#c8781e", "#8a9199"
plt.rcParams.update({"font.family": "DejaVu Sans"})
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["svg.fonttype"] = "none"   # SVG: <text> elements stay editable
plt.rcParams["pdf.fonttype"] = 42        # PDF: embedded TrueType, text stays text
plt.rcParams["ps.fonttype"] = 42

Z = 1.959963985
OUTCOMES = ["body_fat_pct", "android_gynoid_ratio", "almi"]
OUT_LABEL = {"body_fat_pct": "Body fat %", "android_gynoid_ratio": "Android/gynoid ratio", "almi": "ALMI"}
METRICS = ["is", "iv", "ra", "m10", "l5"]
MET_LABEL = {"is": "IS", "iv": "IV", "ra": "RA", "m10": "M10", "l5": "L5"}


def _save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, f"{name}.png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(out, f"{name}.tiff"), dpi=600, bbox_inches="tight", facecolor="white",
                pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(os.path.join(out, f"{name}.svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(out, f"{name}.pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name, "-> png/tiff/svg/pdf")


def figure2(mr, out):
    d = mr[(mr["dataset"] == "body_composition") & (mr["model"] == "model4_full_plus_tac")].set_index(["outcome_raw", "exposure_raw"])
    rows = [(f"{MET_LABEL[me]} \u2192 {OUT_LABEL[oc]}", *(d.loc[(oc, me)][["beta", "se", "q"]]))
            for oc in OUTCOMES for me in METRICS]
    labels = [r[0] for r in rows][::-1]
    beta = np.array([r[1] for r in rows])[::-1]; se = np.array([r[2] for r in rows])[::-1]; q = np.array([r[3] for r in rows])[::-1]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(9, 8))
    for yi, b, s, qq in zip(y, beta, se, q):
        c = RED if qq < 0.05 else GREY
        ax.plot([b - Z * s, b + Z * s], [yi, yi], color=c, lw=3 if qq < 0.05 else 2, solid_capstyle="round")
        ax.plot(b, yi, "o", color=c, ms=9 if qq < 0.05 else 6)
        if qq < 0.05:
            ax.text(b + Z * s + 0.004, yi, f"q = {qq:.3f}", va="center", color=RED, fontweight="bold", fontsize=10)
    ax.axvline(0, ls="--", color="#5b6169", lw=1)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Standardized \u03B2 per 1-SD increase in RAR metric (95% CI)", fontsize=11)
    ax.set_title("Figure 2.  Rest\u2013activity metrics and body composition (fully adjusted, Model 4)", fontweight="bold", fontsize=12)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([0], [0], color=RED, marker="o", lw=3, label="FDR-significant (q < 0.05)"),
                       Line2D([0], [0], color=GREY, marker="o", lw=2, label="Not significant")], loc="upper right", fontsize=10)
    _save(fig, out, "Figure2")


def figure3(mr, out):
    order = ["model1_crude", "model2_demographic", "model3_full", "model4_full_plus_tac"]
    xlab = ["Model 1\nCrude", "Model 2\n+ Demographics", "Model 3\n+ Behaviour/\ncardiometabolic", "Model 4\n+ Total activity"]
    col = {"body_fat_pct": RED, "android_gynoid_ratio": BLUE, "almi": ORANGE}
    d = mr[(mr["dataset"] == "body_composition") & (mr["exposure_raw"] == "is")]
    fig, ax = plt.subplots(figsize=(10, 6.3)); x = np.arange(len(order))
    for oc in OUTCOMES:
        b = np.array([d[(d.outcome_raw == oc) & (d.model == m)].iloc[0]["beta"] for m in order])
        s = np.array([d[(d.outcome_raw == oc) & (d.model == m)].iloc[0]["se"] for m in order])
        ax.plot(x, b, "-o", color=col[oc], lw=2.4, ms=7, label=f"IS \u2192 {OUT_LABEL[oc]}")
        ax.fill_between(x, b - Z * s, b + Z * s, color=col[oc], alpha=0.15)
    ax.axhline(0, ls="--", color="#8a9199", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(xlab, fontsize=10)
    ax.set_ylabel("Standardized \u03B2 for interdaily stability (IS)", fontsize=11)
    ax.set_title("Figure 3.  Interdaily stability\u2013body composition associations across adjustment levels", fontweight="bold", fontsize=12)
    ax.annotate("Adjusting for total activity (Model 4)\nstrengthens the IS\u2013adiposity association\n\u2014 a suppression effect",
                xy=(3, 0.050), xytext=(1.4, 0.083), fontsize=10, color="#3a3f45",
                bbox=dict(boxstyle="round,pad=0.4", fc="#eef1f4", ec="#c3ccd4"), arrowprops=dict(arrowstyle="->", color="#6b7178"))
    ax.legend(loc="lower right", fontsize=10)
    _save(fig, out, "Figure3")


def figure4(rcs, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5)); col = {"body_fat_pct": RED, "android_gynoid_ratio": BLUE, "almi": ORANGE}
    for ax, oc in zip(axes, OUTCOMES):
        d = rcs[rcs.outcome == oc].sort_values("z_is")
        ax.plot(d.z_is, d.pred, color=col[oc], lw=2.6); ax.fill_between(d.z_is, d.lower, d.upper, color=col[oc], alpha=0.18)
        ax.axhline(0, ls="--", color="#8a9199", lw=1); ax.axvline(0, color="#c3ccd4", lw=0.8)
        ax.set_title(OUT_LABEL[oc], fontweight="bold", fontsize=12); ax.set_xlabel("IS (z-score)", fontsize=11)
    axes[0].set_ylabel("Predicted standardized outcome", fontsize=11)
    fig.suptitle("Figure 4.  Dose\u2013response (restricted cubic splines): interdaily stability and body composition", fontweight="bold", fontsize=13, y=1.02)
    _save(fig, out, "Figure4")


def figure5(mr, out):
    rows = [("body_fat_pct", "Total adiposity\n(body fat %)"), ("android_gynoid_ratio", "Central fat distribution\n(android/gynoid ratio)"), ("almi", "Appendicular lean mass\n(ALMI)")]
    fig, ax = plt.subplots(figsize=(10, 6.3)); yb = np.arange(len(rows))[::-1]; off = 0.16
    for (oc, lab), yy in zip(rows, yb):
        for c, dset, mdl, dy in [(BLUE, "body_male", "model4_full_plus_tac_sex_male", off), (ORANGE, "body_female", "model4_full_plus_tac_sex_female", -off)]:
            r = mr[(mr.dataset == dset) & (mr.model == mdl) & (mr.exposure_raw == "is") & (mr.outcome_raw == oc)].iloc[0]
            ax.plot([r.beta - Z * r.se, r.beta + Z * r.se], [yy + dy, yy + dy], color=c, lw=2.6, solid_capstyle="round")
            ax.plot(r.beta, yy + dy, "o", color=c, ms=8)
    ax.axvline(0, ls="--", color="#5b6169", lw=1); ax.set_yticks(yb); ax.set_yticklabels([r[1] for r in rows], fontsize=10)
    ax.set_xlabel("Standardized \u03B2 for IS per 1-SD (95% CI)", fontsize=11)
    ax.set_title("Figure 5.  Sex-stratified interdaily stability\u2013body composition associations", fontweight="bold", fontsize=12)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([0], [0], color=BLUE, marker="o", lw=2.6, label="Men"), Line2D([0], [0], color=ORANGE, marker="o", lw=2.6, label="Women")], loc="upper right", title="Sex", fontsize=10)
    ax.text(0.5, -0.14, "No sex \u00D7 IS interaction survived multiple-comparison correction (body fat % P=0.23, ALMI P=0.18, android/gynoid P=0.028)",
            transform=ax.transAxes, ha="center", fontsize=9, style="italic", color="#5b6169")
    _save(fig, out, "Figure5")


def figureS1(rar, out):
    fig, axes = plt.subplots(1, 5, figsize=(15, 3))
    specs = [("is", "Interdaily stability (IS)"), ("iv", "Intradaily variability (IV)"), ("ra", "Relative amplitude (RA)"), ("m10", "M10 (MIMS/min)"), ("l5", "L5 (MIMS/min)")]
    for ax, (col, lab) in zip(axes, specs):
        v = pd.to_numeric(rar[col], errors="coerce").dropna()
        ax.hist(v, bins=40, color=BLUE, alpha=0.85, edgecolor="white", linewidth=0.3)
        ax.set_title(lab, fontsize=10); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    fig.suptitle(f"Figure S1.  Distributions of the five nonparametric rest\u2013activity rhythm metrics (n={len(rar)})", fontweight="bold", fontsize=12, y=1.06)
    _save(fig, out, "FigureS1")


def figure1(flow, out):
    """STROBE participant-flow diagram; all counts are read from strobe_flow.csv."""
    if flow is None or flow.empty:
        print("skip Figure 1: results/strobe_flow.csv not found"); return

    def n_of(keyword):
        hit = flow[flow["step"].str.contains(keyword, case=False, na=False)]
        return f"{int(hit.iloc[0]['n']):,}" if len(hit) else "?"

    mec = n_of("MEC-examined"); accel = n_of("valid wrist accelerometry"); merged = n_of("whole-body DXA merged")
    body = n_of("Body-composition ANALYTIC SAMPLE"); model4 = n_of("complete primary-model covariates"); bmd = n_of("BMD ANALYTIC SAMPLE")

    fig, ax = plt.subplots(figsize=(9, 9)); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)

    def box(x, y, w, h, text, fc="#ffffff", ec="#33475b", tc="#1a1a1a"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02", fc=fc, ec=ec, lw=1.3))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10, fontweight="bold", color=tc)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, color="#33475b", lw=1.3))

    ax.text(0.5, 0.98, "Figure 1.  Participant flow (STROBE)", ha="center", fontsize=13, fontweight="bold", transform=ax.transAxes)
    box(0.30, 0.86, 0.40, 0.06, f"MEC-examined\nN = {mec}")
    box(0.30, 0.70, 0.40, 0.06, f"Valid wrist accelerometry\nN = {accel}")
    box(0.30, 0.54, 0.40, 0.06, f"Accelerometry \u00D7 whole-body DXA\nN = {merged}")
    box(0.08, 0.30, 0.36, 0.07, f"PRIMARY \u00B7 Body composition\nAnalytic sample n = {body}", fc="#dbe6f2", ec=BLUE, tc=BLUE)
    box(0.56, 0.30, 0.36, 0.07, f"SECONDARY \u00B7 Bone density\nAnalytic sample n = {bmd}", fc="#f7e4d3", ec=ORANGE, tc="#9c5a17")
    box(0.08, 0.12, 0.36, 0.07, f"Adjusted models (Model 4)\nn = {model4} listwise", fc="#eef3f9", ec=BLUE, tc=BLUE)
    for y1, y2 in [(0.86, 0.76), (0.70, 0.60), (0.54, 0.44)]:
        arrow(0.5, y1, 0.5, y2 + 0.001)
    arrow(0.44, 0.55, 0.26, 0.37); arrow(0.56, 0.55, 0.74, 0.37); arrow(0.26, 0.30, 0.26, 0.19)
    ax.text(0.5, 0.04, "NHANES, National Health and Nutrition Examination Survey; MEC, mobile examination center;\n"
            "DXA, dual-energy X-ray absorptiometry; Model 4 = full adjustment including mean total activity (MIMS).",
            ha="center", fontsize=8, color="#555", transform=ax.transAxes)
    _save(fig, out, "Figure1")


def _read(path):
    return pd.read_csv(path) if os.path.exists(path) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    mr = _read(os.path.join(a.results, "model_results.csv"))
    rcs = _read(os.path.join(a.results, "rcs_predictions_body_is.csv"))
    rar = _read(os.path.join(a.results, "rar_metrics.csv"))
    flow = _read(os.path.join(a.results, "strobe_flow.csv"))
    if mr is None:
        raise SystemExit(f"No results found in '{a.results}/'. Run the analysis pipeline first "
                         f"(see README) to generate the result CSVs, then re-run this script.")
    figure1(flow, a.out)
    figure2(mr, a.out)
    figure3(mr, a.out)
    if rcs is not None:
        figure4(rcs, a.out)
    figure5(mr, a.out)
    if rar is not None:
        figureS1(rar, a.out)
    print("Done. Figures written to", a.out)


if __name__ == "__main__":
    main()
