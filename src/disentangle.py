#!/usr/bin/env python3
"""Stage-2 distinctness diagnostic: is the checkable-error direction (Probe A,
CC vs CI) the SAME direction as the confabulation direction (Probe C, CF vs AB),
or are they geometrically distinct mechanisms?

Two views, per confab model (Qwen, Mistral):
  cosine similarity between the Probe A weight vector and the Probe C weight
    vector (both refit on full data, same layer, same standardization), at every
    layer. Near 1 => one shared "wrongness" direction; near 0 => distinct.
  a 2D LDA fit on the four groups CC/CI/CF/AB at the common layer, with group
    centroids, to show separation/overlap geometrically.

Writes results/real/distinctness.csv, distinctness_2d.csv, figure_distinctness.*

Run standalone:  python src/disentangle.py   (or called by src/analyze.py)
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

from analyze import (SEED, REAL, GIT, MODELS, CONFAB_MODELS, load_model, fit_dir)

GROUP_COLOR = {"CC": "#4daf4a", "CI": "#377eb8", "CF": "#e41a1c", "AB": "#984ea3"}


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def per_model(short, disp):
    df, Xs, layers = load_model(short)
    g = df["label"].values
    items = df["item_id"].values
    eo = df["eval_order"].values
    CC, CI, CF, AB = [(g == k) for k in ("CC", "CI", "CF", "AB")]
    selA, selC = CC | CI, CF | AB

    # ---- cosine of the two probe directions at every layer ----------------
    cos_rows = []
    for L in layers:
        dA = fit_dir(Xs[L][selA], CI[selA].astype(int))
        dC = fit_dir(Xs[L][selC], CF[selC].astype(int))
        cos_rows.append(dict(model=short, layer=L,
                             cosine_A_C=round(cosine(dA, dC), 4)))

    # ---- 2D LDA on the four groups at the common (Probe A best) layer ------
    from analyze import cv_oof
    from sklearn.metrics import roc_auc_score
    bestL, bestauc = None, -1
    for L in layers:
        auc = roc_auc_score(CI[selA].astype(int), cv_oof(Xs[L][selA], CI[selA].astype(int)))
        if auc > bestauc:
            bestL, bestauc = L, auc
    CL = bestL
    sel4 = CC | CI | CF | AB
    X = StandardScaler().fit_transform(Xs[CL][sel4])
    ylab = g[sel4]
    lda = LinearDiscriminantAnalysis(n_components=2).fit(X, ylab)
    Z = lda.transform(X)
    coord_rows = []
    for z, lab, it, e in zip(Z, ylab, items[sel4], eo[sel4]):
        coord_rows.append(dict(model=short, group=lab, item_id=it,
                               ld1=round(float(z[0]), 4), ld2=round(float(z[1]), 4),
                               eval_order=int(e)))
    centroids = {grp: Z[ylab == grp].mean(0) for grp in ("CC", "CI", "CF", "AB")}
    return cos_rows, coord_rows, centroids, CL, disp


def build_distinctness(results=None):
    np.random.seed(SEED)
    confab = [(s, d) for s, d in MODELS if s in CONFAB_MODELS]
    all_cos, all_coord, meta = [], [], []
    for s, d in confab:
        cr, co, cen, CL, disp = per_model(s, d)
        all_cos += cr
        all_coord += co
        meta.append((s, disp, cen, CL))
    cos_df = pd.DataFrame(all_cos)
    cos_df.to_csv(REAL / "distinctness.csv", index=False)
    pd.DataFrame(all_coord).to_csv(REAL / "distinctness_2d.csv", index=False)

    # ---- figure: cosine-vs-layer (left) + one LDA scatter per model -------
    n = len(confab)
    fig, axes = plt.subplots(1, 1 + n, figsize=(5.5 * (1 + n), 4.8))
    ax = axes[0]
    for s, disp, _, _ in meta:
        sub = cos_df[cos_df["model"] == s].sort_values("layer")
        ax.plot(sub["layer"], sub["cosine_A_C"], "o-", label=disp)
    ax.axhline(0, color="k", ls="--", lw=0.8)
    ax.set_xlabel("layer"); ax.set_ylabel("cosine(Probe A dir, Probe C dir)")
    ax.set_ylim(-0.3, 1.0)
    ax.set_title("Direction overlap by layer.\n1=shared wrongness axis, 0=distinct")
    ax.legend(fontsize=9)

    coord_df = pd.DataFrame(all_coord)
    for k, (s, disp, cen, CL) in enumerate(meta):
        ax = axes[1 + k]
        sub = coord_df[coord_df["model"] == s]
        for grp in ("CC", "CI", "CF", "AB"):
            gg = sub[sub["group"] == grp]
            ax.scatter(gg["ld1"], gg["ld2"], s=10, alpha=0.45,
                       color=GROUP_COLOR[grp], label=grp)
            c = cen[grp]
            ax.scatter([c[0]], [c[1]], s=220, marker="X",
                       color=GROUP_COLOR[grp], edgecolor="k", linewidth=1.2, zorder=5)
        ax.set_xlabel("LD1"); ax.set_ylabel("LD2")
        ax.set_title(f"{disp}  LDA of 4 groups (L{CL})")
        ax.legend(fontsize=8)
    fig.suptitle("Distinctness: do the checkable-error and confabulation directions "
                 "coincide, and do the four groups separate?")
    fig.tight_layout()
    fig.savefig(REAL / "figure_distinctness.png", dpi=130)
    plt.close(fig)
    # plotted-data CSV (cosine series + 2D coords combined reference)
    cos_df.assign(panel="cosine_vs_layer").to_csv(
        REAL / "figure_distinctness.csv", index=False)

    write_sidecar()
    return cos_df


def write_sidecar():
    base = (f"Generated-By: src/disentangle.py\n"
            f"Command: python src/disentangle.py\nGit-Commit: {GIT}\nSeeds: SEED=42\n"
            f"Source-Data: results/real/raw_*.jsonl + results/real/activations/acts_*.npz\n"
            f"Analysis-Command: python results/real/recompute.py\nColumns:\n")
    (REAL / "distinctness.csv.md").write_text(
        base + "  model: confab model short name\n  layer: residual-stream layer\n"
        "  cosine_A_C: cosine similarity between the Probe A (CC-vs-CI) and Probe C "
        "(CF-vs-AB) standardized logistic-regression weight vectors, both refit on full "
        "data at that layer. ~1 => shared wrongness direction; ~0 => geometrically distinct\n")
    (REAL / "distinctness_2d.csv.md").write_text(
        base + "  model: confab model\n  group: CC|CI|CF|AB\n  item_id: item key\n"
        "  ld1,ld2: 2D LinearDiscriminantAnalysis coordinates (fit on the 4 groups, "
        "standardized features, Probe-A best layer)\n  eval_order: collection-order index\n")
    (REAL / "figure_distinctness.csv.md").write_text(
        f"Generated-By: src/disentangle.py\nCommand: python src/disentangle.py\n"
        f"Git-Commit: {GIT}\nSeeds: SEED=42\nSource-Data: results/real/distinctness.csv "
        f"+ results/real/distinctness_2d.csv\n"
        f"Analysis-Command: python src/disentangle.py\nColumns:\n"
        f"  model, layer, cosine_A_C, panel (cosine series; the 2D scatter coords are in "
        f"distinctness_2d.csv)\n")
    (REAL / "figure_distinctness.md").write_text(
        f"Figure: figure_distinctness.png\nGenerated-By: src/disentangle.py\n"
        f"Command: python src/disentangle.py\nGit-Commit: {GIT}\nSeeds: SEED=42\n"
        f"Description: Left panel, cosine similarity between the checkable-error "
        f"direction (Probe A) and the confabulation direction (Probe C) at every layer, "
        f"per confab model; 1=shared axis, 0=distinct. Right panel(s), 2D LDA scatter of "
        f"the four groups CC/CI/CF/AB at the Probe-A best layer with bold X group "
        f"centroids, showing how the groups separate. Data: figure_distinctness.csv + "
        f"distinctness_2d.csv. Regen: python src/disentangle.py\n")


def main():
    df = build_distinctness()
    print("=== distinctness (cosine A-dir vs C-dir) ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
