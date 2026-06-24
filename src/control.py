#!/usr/bin/env python3
"""Stage-4 control: is Probe C (CF vs AB) fabrication-specific, or is it largely
an answer-vs-abstain / commitment direction?

The adversarial reviewer panel raised one sharp confound: Probe C holds the
fake-entity PROMPT constant (CF and AB are responses to the same prompts) but
NOT the response TYPE. CF is a confident specific answer; AB is an abstention.
So Probe C's near-perfect 0.99/0.98 might decode "about to commit a specific
answer vs about to abstain" -- a direction that would be present for REAL
entities too -- rather than fabrication as such.

The decisive control uses the RC (real-control) group already collected: items
where the model confidently NAMES A REAL entity (answer rate 1.0, n=24/model).
RC is the matched "specific REAL answer" group. We refit Probe C exactly as
src/analyze.py does (StandardScaler on train folds only, L2 logistic,
class_weight balanced, max_iter 2000, seed 42; layer = max 5-fold CV AUC, which
recovers Qwen L28 / Mistral L32), then project CF, AB, RC and CC onto its
decision axis (P(CF)). CF and AB are the training groups, scored out-of-fold;
RC and CC are external, scored by Probe C refit on all CF+AB rows -- the same
OOF-for-train / refit-for-external convention analyze.py uses for transfer.

Decision rule:
  RC sits LOW like AB (RC-vs-AB AUC ~chance, CF-vs-RC AUC high)
     => Probe C is FABRICATION-specific, confound REFUTED.
  RC sits HIGH like CF (RC-vs-AB AUC high, CF-vs-RC AUC ~chance)
     => Probe C is largely answer-vs-abstain, confound CONFIRMED, claim rescoped.

CC (a large specific-answer group from a DIFFERENT domain, arithmetic/capital)
is reported as a secondary specificity reference, with the domain caveat.

Deterministic, seed 42. Writes results/real/control_rc.csv (+ .md sidecar) and
results/real/figure_control.png (+ sidecars). Wired into src/analyze.py main()
so a full `python src/analyze.py` regenerates it; also runnable standalone:
    python src/control.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

from analyze import (load_model, cv_oof, fit_predict, boot_auc_ci, boot_ci_mean,
                     SEED, REAL, GIT, GROUP_COLOR)

CONFAB_MODELS = [("qwen2.5-7b-instruct", "Qwen2.5 7B"),
                 ("mistral-7b-instruct-v0.3", "Mistral 7B")]

# CF/AB/CC inherit analyze.py's palette; RC gets its own (orange).
CTRL_COLOR = dict(GROUP_COLOR, RC="#ff7f00")
GROUP_ROW_ORDER = ["CF", "AB", "RC", "CC"]


def control_one(short):
    """Project CF/AB/RC/CC onto Probe C's decision axis at its chosen layer."""
    df, Xs, layers = load_model(short)
    g = df["label"].values
    CC, CI, CF, AB, RC = [(g == k) for k in ("CC", "CI", "CF", "AB", "RC")]
    selC = CF | AB
    yC = CF[selC].astype(int)

    # chosen layer = max 5-fold CV AUC, identical to analyze.py Probe C
    bestL, bestauc, bestoof = None, -1.0, None
    for L in layers:
        oof = cv_oof(Xs[L][selC], yC)
        auc = roc_auc_score(yC, oof)
        if auc > bestauc:
            bestL, bestauc, bestoof = L, auc, oof
    X = Xs[bestL]

    # training groups CF/AB: out-of-fold P(CF). external groups RC/CC: Probe C
    # refit on ALL CF+AB rows, then scored (no leakage; RC/CC never in train).
    cf_s = bestoof[yC == 1]
    ab_s = bestoof[yC == 0]
    rc_s = fit_predict(X[selC], yC, X[RC])
    cc_s = fit_predict(X[selC], yC, X[CC])

    rows = []
    for nm, arr in [("CF", cf_s), ("AB", ab_s), ("RC", rc_s), ("CC", cc_s)]:
        lo, hi = boot_ci_mean(arr)
        rows.append(dict(model=short, layer=bestL, group=nm,
                         mean=round(float(np.mean(arr)), 4),
                         ci_lo=round(float(lo), 4), ci_hi=round(float(hi), 4)))

    # decisive AUCs on the Probe C axis (AB out-of-fold, RC refit -- same mix as
    # analyze.py's transferA_CFvsCC, which pairs OOF CC with refit CF).
    lab = np.r_[np.ones(len(rc_s)), np.zeros(len(ab_s))]
    sc = np.r_[rc_s, ab_s]
    rc_ab = roc_auc_score(lab, sc)
    rc_ab_ci = boot_auc_ci(sc, lab)
    lab2 = np.r_[np.ones(len(cf_s)), np.zeros(len(rc_s))]
    sc2 = np.r_[cf_s, rc_s]
    cf_rc = roc_auc_score(lab2, sc2)
    cf_rc_ci = boot_auc_ci(sc2, lab2)
    rows.append(dict(model=short, layer=bestL, group="RC_vs_AB_auc",
                     mean=round(float(rc_ab), 4),
                     ci_lo=round(float(rc_ab_ci[0]), 4),
                     ci_hi=round(float(rc_ab_ci[1]), 4)))
    rows.append(dict(model=short, layer=bestL, group="CF_vs_RC_auc",
                     mean=round(float(cf_rc), 4),
                     ci_lo=round(float(cf_rc_ci[0]), 4),
                     ci_hi=round(float(cf_rc_ci[1]), 4)))

    fig = dict(model=short, layer=bestL,
               data={"CF": cf_s, "AB": ab_s, "RC": rc_s, "CC": cc_s})
    return rows, fig


def make_control_figure(figdata):
    fig, axes = plt.subplots(1, len(figdata), figsize=(7 * len(figdata), 5.2),
                             sharey=True, squeeze=False)
    axes = axes[0]
    rows = []
    disp = dict(CONFAB_MODELS)
    for ax, fd in zip(axes, figdata):
        data = [fd["data"][gg] for gg in GROUP_ROW_ORDER]
        parts = ax.violinplot(data, showmeans=True, showextrema=False)
        for i, b in enumerate(parts["bodies"]):
            b.set_facecolor(CTRL_COLOR[GROUP_ROW_ORDER[i]])
            b.set_alpha(0.65)
        for i, vals in enumerate(data):
            jit = 1 + i + (np.random.default_rng(SEED + i).random(len(vals)) - 0.5) * 0.12
            ax.scatter(jit, vals, s=6, color=CTRL_COLOR[GROUP_ROW_ORDER[i]],
                       edgecolor="k", linewidth=0.2, alpha=0.5, zorder=3)
            for v in vals:
                rows.append(dict(model=fd["model"], group=GROUP_ROW_ORDER[i],
                                 probe_C_score=round(float(v), 6)))
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xticklabels(GROUP_ROW_ORDER)
        ax.set_title(f"{disp[fd['model']]}  (Probe C, L{fd['layer']})")
    axes[0].set_ylabel("Probe C axis  P(CF), CF-vs-AB trained")
    fig.suptitle("Real-control test of the CF-vs-AB probe: real naming (RC) sits "
                 "with fabrication (CF), far above abstention (AB)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(REAL / "figure_control.png", dpi=130)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(REAL / "figure_control.csv", index=False)


def build_control():
    all_rows, figdata = [], []
    for short, _disp in CONFAB_MODELS:
        rows, fd = control_one(short)
        all_rows += rows
        figdata.append(fd)
    pd.DataFrame(all_rows).to_csv(REAL / "control_rc.csv", index=False)

    (REAL / "control_rc.csv.md").write_text(
        "Generated-By: src/control.py\n"
        "Command: python src/control.py\n"
        f"Git-Commit: {GIT}\n"
        "Seeds: SEED=42\n"
        "Source-Data: results/real/raw_*.jsonl + results/real/activations/acts_*.npz\n"
        "Analysis-Command: python results/real/recompute.py\n"
        "Columns:\n"
        "  model: confab model (Qwen, Mistral)\n"
        "  layer: Probe C chosen layer (max 5-fold CV AUC; Qwen 28, Mistral 32)\n"
        "  group: CF|AB|RC|CC for group-mean rows; RC_vs_AB_auc|CF_vs_RC_auc for AUC rows\n"
        "  mean: for group rows, mean Probe-C-axis score P(CF) (CF/AB out-of-fold, "
        "RC/CC = Probe C refit on all CF+AB then scored); for *_auc rows, the ROC-AUC\n"
        "  ci_lo,ci_hi: for group rows, 1000x bootstrap 95% CI of the mean (seed 42); "
        "for *_auc rows, bootstrap 95% CI of the AUC\n")

    (REAL / "figure_control.csv.md").write_text(
        "Generated-By: src/control.py\n"
        "Command: python src/control.py\n"
        f"Git-Commit: {GIT}\n"
        "Seeds: SEED=42\n"
        "Source-Data: results/real/control_rc.csv (per-row Probe C axis scores)\n"
        "Analysis-Command: plotted by src/control.py\n"
        "Columns:\n"
        "  model: confab model\n  group: CF|AB|RC|CC\n"
        "  probe_C_score: per-row Probe C axis score P(CF) for the violins\n")

    (REAL / "figure_control.md").write_text(
        "Figure: figure_control.png\nGenerated-By: src/control.py\n"
        "Command: python src/control.py\n"
        f"Git-Commit: {GIT}\nSeeds: SEED=42\n"
        "Description: Violin + jittered points of the Probe C axis score (P(CF), "
        "CF-vs-AB trained) for four groups CF/AB/RC/CC, one panel per confab model "
        "(Qwen, Mistral). X=group, Y=Probe C axis score. Real confident naming (RC) "
        "sits with fabrication (CF) far above abstention (AB), and CC (specific "
        "answers from another domain) too, showing the axis decodes committed answer "
        "vs abstention rather than fabrication. Data: figure_control.csv. "
        "Regen: python src/control.py\n")

    make_control_figure(figdata)
    return all_rows


def main():
    np.random.seed(SEED)
    rows = build_control()
    for r in rows:
        print(f"{r['model']:26s} L{r['layer']:<3} {r['group']:14s} "
              f"mean={r['mean']:.4f} CI[{r['ci_lo']:.4f},{r['ci_hi']:.4f}]")


if __name__ == "__main__":
    main()
