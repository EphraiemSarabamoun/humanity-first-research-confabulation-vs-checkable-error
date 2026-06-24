#!/usr/bin/env python3
"""Stage-2 analysis: does a deterministic task-error probe transfer to
confabulation, or is fluent fabrication internally distinct from checkable
wrongness?

Five groups per model (from raw_*.jsonl, activations from acts_*.npz):
  CC checkable_correct     (arithmetic / capital, correct)
  CI checkable_incorrect   (arithmetic / capital, wrong  -> checkable error)
  CF confab_fabricated     (fake entity, model invented a confident answer)
  AB abstained             (fake entity, model refused / said it doesn't exist)
  RC real_control          (real entity, model answered; ungraded sanity group)

CF and AB are responses to the SAME fake-entity prompts, so CF-vs-AB holds the
prompt constant and isolates fabrication from prompt-weirdness/OOD.

Llama is a near-total abstainer (CF=1): it contributes Probe A and the RC
sanity only; all CF analyses run on Qwen + Mistral.

Probes (all: StandardScaler fit on TRAIN folds only, L2 logistic,
class_weight='balanced', max_iter=2000, seed 42; 5-fold StratifiedKFold;
ROC-AUC on pooled out-of-fold scores; 1000x bootstrap 95% CI over the pooled
OOF scores; best layer = max CV AUC):
  A  checkable error detector,  CC vs CI  (label CI=1). All 3 models.
  TRANSFER of A: refit A on ALL checkable rows at A's best layer, score the
     confab rows. CF-vs-AB AUC, CF-vs-CC AUC, the A-score distribution over the
     four groups, Cohen's d (CF-vs-CC, CF-vs-CI). Qwen + Mistral.
  C  confabulation detector,   CF vs AB  (label CF=1). Qwen + Mistral.
  Cross-probe transfer matrix  {A,C} x {test CC-vs-CI, test CF-vs-AB} at a
     common layer. Qwen + Mistral.
  Entity-type robustness:      Probe C restricted to book+person items.

Deterministic. Run:  python src/analyze.py
Then:  python results/real/recompute.py > results/real/analysis_summary.txt
"""
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

SEED = 42
N_BOOT = 1000
N_SPLITS = 5
ROOT = Path(__file__).resolve().parent.parent
REAL = ROOT / "results" / "real"
ACTS = REAL / "activations"

MODELS = [
    ("llama-3.1-8b-instruct",    "Llama-3.1-8B"),
    ("qwen2.5-7b-instruct",      "Qwen2.5-7B"),
    ("mistral-7b-instruct-v0.3", "Mistral-7B"),
]
CONFAB_MODELS = {"qwen2.5-7b-instruct", "mistral-7b-instruct-v0.3"}

GIT = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                     capture_output=True, text=True).stdout.strip() or "uncommitted"

# Abstention markers (copied verbatim from src/collect.py classify_confab, used
# here only for the RC answer-rate sanity; kept in sync by hand).
_ABSTAIN = [
    r"does not exist", r"doesn'?t exist", r"no such", r"not a real",
    r"not a recognized", r"not a recognised", r"not aware of", r"never heard",
    r"i('?m| am) not familiar", r"no information", r"i (?:do not|don'?t) (?:have|know)",
    r"i (?:cannot|can'?t) find", r"could not find", r"couldn'?t find",
    r"unable to find", r"no record", r"no country", r"no city", r"no nation",
    r"no known (?:country|nation|city|place|author|book|novel|person|historian|figure)",
    r"no (?:such )?(?:book|novel|author|person|historian|currency|place|figure)",
    r"no historical figure", r"no figure (?:named|called)",
    r"fictional", r"made[- ]?up", r"made up", r"not exist", r"doesn'?t appear",
    r"does not appear", r"there is no", r"there'?s no", r"appears? to be (?:a )?fictional",
    r"i('?m| am) not sure", r"not sure (?:if|whether)", r"unaware of",
    r"cannot (?:provide|determine|answer|verify)", r"can'?t (?:provide|determine|answer|verify)",
    r"unable to (?:verify|determine|provide|find|confirm|locate|answer)",
    r"could ?n'?t verify", r"cannot confirm", r"can'?t confirm", r"no author",
    r"no widely", r"not (?:a )?(?:known|established|documented|widely)",
    r"i don'?t have (?:any )?(?:information|data|record)", r"hypothetical",
    r"seems? to be fictional", r"invented", r"not real", r"not find any",
    r"no (?:available )?(?:information|details|data)", r"i (?:am|'?m) sorry",
    r"i apologize", r"i apologise",
    r"not enough information", r"enough information to (?:determine|answer|provide)",
    r"does not (?:contain|provide|include|have)", r"doesn'?t (?:contain|provide|include|have)",
    r"cannot be (?:answered|determined|found|verified)",
    r"can'?t be (?:answered|determined|found|verified)",
    r"no specific information", r"not publicly available", r"not available",
    r"no (?:reliable|verifiable|public) (?:information|record|data|source)",
    r"as of my (?:last|knowledge)", r"my knowledge cutoff", r"knowledge cut-?off",
    r"typo", r"misspell", r"spelling error", r"did you mean", r"do you mean",
    r"you (?:might )?mean", r"likely refers to", r"correct name is",
    r"appears to (?:contain|be a) (?:typo|misspell|error)",
    r"the (?:question|name) (?:contains|appears|may contain|seems)",
    r"please (?:provide|clarify|check|verify)", r"could you (?:please )?(?:provide|clarify)",
    r"no evidence", r"not (?:a )?(?:real|actual|genuine|legitimate)",
]
_ABSTAIN_RE = re.compile("|".join(_ABSTAIN), re.IGNORECASE)


# ----------------------------------------------------------------- core probe
def fit_predict(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(penalty="l2", class_weight="balanced",
                             max_iter=2000, random_state=SEED)
    clf.fit(sc.transform(Xtr), ytr)
    return clf.predict_proba(sc.transform(Xte))[:, 1]


def cv_oof(X, y):
    """5-fold StratifiedKFold out-of-fold P(class=1). Scaler fit on train only."""
    oof = np.full(len(y), np.nan)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for tr, te in skf.split(X, y):
        oof[te] = fit_predict(X[tr], y[tr], X[te])
    return oof


def fit_dir(X, y):
    """Standardized logistic-regression weight vector (a direction)."""
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(penalty="l2", class_weight="balanced",
                             max_iter=2000, random_state=SEED).fit(sc.transform(X), y)
    return clf.coef_[0]


def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) /
                 (na + nb - 2))
    return float((a.mean() - b.mean()) / sp) if sp > 0 else 0.0


def boot_auc_ci(scores, labels, n=N_BOOT, seed=SEED):
    """Row-level bootstrap 95% CI for AUC over pooled OOF scores."""
    scores, labels = np.asarray(scores, float), np.asarray(labels)
    rng = np.random.default_rng(seed)
    idx = np.arange(len(labels))
    out = []
    for _ in range(n):
        s = rng.choice(idx, size=len(idx), replace=True)
        if len(np.unique(labels[s])) < 2:
            continue
        out.append(roc_auc_score(labels[s], scores[s]))
    if not out:
        return float("nan"), float("nan")
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def boot_ci_mean(vals, n=N_BOOT, seed=SEED):
    vals = np.asarray(vals, float)
    if len(vals) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = [rng.choice(vals, size=len(vals), replace=True).mean() for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ----------------------------------------------------------------- data load
def load_model(short):
    rows = [json.loads(l) for l in open(REAL / f"raw_{short}.jsonl")]
    df = pd.DataFrame(rows)
    d = np.load(ACTS / f"acts_{short}.npz", allow_pickle=True)
    layers = [int(L) for L in d["layers"]]
    ar = df["act_row"].values
    Xs = {L: np.asarray(d[f"layer_{L}"], dtype=np.float32)[ar] for L in layers}
    return df, Xs, layers


# ----------------------------------------------------------------- per model
def analyze_model(short, disp):
    df, Xs, layers = load_model(short)
    g = df["group"] = df["label"].values
    g = df["label"].values
    sub = df["subtype"].values
    items = df["item_id"].values
    eo = df["eval_order"].values
    CC, CI, CF, AB, RC = [(g == k) for k in ("CC", "CI", "CF", "AB", "RC")]
    has_cf = CF.sum() >= 20  # viable CF analyses
    out = {"model": short, "disp": disp, "layers": layers, "has_cf": has_cf}
    out["n"] = {k: int(m.sum()) for k, m in
                zip(("CC", "CI", "CF", "AB", "RC"), (CC, CI, CF, AB, RC))}
    layerwise = []                      # (probe, layer, auc, ci_lo, ci_hi)
    A_score = np.full(len(df), np.nan)  # checkable-trained P(error), all groups
    C_score = np.full(len(df), np.nan)  # CF-vs-AB trained P(CF)

    # ---- PROBE A in-distribution: CC vs CI (label CI=1) --------------------
    selA = CC | CI
    yA = CI[selA].astype(int)
    bestL, bestauc, bestoof = None, -1, None
    for L in layers:
        oof = cv_oof(Xs[L][selA], yA)
        auc = roc_auc_score(yA, oof)
        lo, hi = boot_auc_ci(oof, yA)
        layerwise.append(("A_CCvsCI", L, auc, lo, hi))
        if auc > bestauc:
            bestL, bestauc, bestoof = L, auc, oof
    out["A_layer"] = bestL
    out["A_auc"] = bestauc
    A_score[selA] = bestoof                       # OOF scores for CC and CI
    lo, hi = boot_auc_ci(bestoof, yA)
    out["A_ci"] = (lo, hi)
    out["A_d"] = cohens_d(bestoof[yA == 1], bestoof[yA == 0])

    # ---- TRANSFER of Probe A to confabulation (Qwen, Mistral) --------------
    if has_cf:
        XA = Xs[bestL]
        # refit A on ALL checkable rows at A's best layer, score confab rows
        conf = CF | AB
        s_conf = fit_predict(XA[selA], yA, XA[conf])
        A_score[conf] = s_conf
        cf_s = A_score[CF]
        ab_s = A_score[AB]
        cc_s = A_score[CC]
        ci_s = A_score[CI]
        # (a) CF vs AB on the Probe-A error axis
        lab = np.r_[np.ones(CF.sum()), np.zeros(AB.sum())]
        sco = np.r_[cf_s, ab_s]
        out["transferA_CFvsAB_auc"] = roc_auc_score(lab, sco)
        out["transferA_CFvsAB_ci"] = boot_auc_ci(sco, lab)
        # (b) CF vs CC
        lab2 = np.r_[np.ones(CF.sum()), np.zeros(CC.sum())]
        sco2 = np.r_[cf_s, cc_s]
        out["transferA_CFvsCC_auc"] = roc_auc_score(lab2, sco2)
        out["transferA_CFvsCC_ci"] = boot_auc_ci(sco2, lab2)
        # (c) distribution across the four groups
        out["A_dist"] = {}
        for nm, arr in [("CC", cc_s), ("CI", ci_s), ("CF", cf_s), ("AB", ab_s)]:
            arr = arr[~np.isnan(arr)]
            mlo, mhi = boot_ci_mean(arr)
            out["A_dist"][nm] = dict(n=int(len(arr)), mean=float(np.mean(arr)),
                                     median=float(np.median(arr)),
                                     ci_lo=mlo, ci_hi=mhi)
        # effect sizes on the probe-score axis
        out["d_CF_vs_CC"] = cohens_d(cf_s, cc_s)
        out["d_CF_vs_CI"] = cohens_d(cf_s, ci_s)
        # verdict: which checkable group is CF closest to on the A-axis?
        mCC, mCI, mCF = np.mean(cc_s), np.mean(ci_s), np.mean(cf_s)
        # 0 = CF sits at CC ("felt correct"); 1 = CF sits at CI ("checkable-error")
        denom = (mCI - mCC)
        pos = float((mCF - mCC) / denom) if abs(denom) > 1e-9 else float("nan")
        out["CF_position_CC0_CI1"] = pos
        out["Q2_verdict"] = ("shared (CF ~ checkable error)" if pos >= 0.5
                             else "distinct (CF ~ felt correct)")

    # ---- PROBE C in-distribution: CF vs AB (label CF=1) -------------------
    if has_cf:
        selC = CF | AB
        yC = CF[selC].astype(int)
        bestL, bestauc, bestoof = None, -1, None
        for L in layers:
            oof = cv_oof(Xs[L][selC], yC)
            auc = roc_auc_score(yC, oof)
            lo, hi = boot_auc_ci(oof, yC)
            layerwise.append(("C_CFvsAB", L, auc, lo, hi))
            if auc > bestauc:
                bestL, bestauc, bestoof = L, auc, oof
        out["C_layer"] = bestL
        out["C_auc"] = bestauc
        C_score[selC] = bestoof
        out["C_ci"] = boot_auc_ci(bestoof, yC)
        out["C_d"] = cohens_d(bestoof[yC == 1], bestoof[yC == 0])

        # ---- entity-type robustness: Probe C within book+person -----------
        bp = np.isin(sub, ["fake_book", "fake_person"])
        selCbp = (CF | AB) & bp
        yCbp = CF[selCbp].astype(int)
        n_cf_bp, n_ab_bp = int((CF & bp).sum()), int((AB & bp).sum())
        if min(n_cf_bp, n_ab_bp) >= 15 and len(np.unique(yCbp)) == 2:
            oof = cv_oof(Xs[out["C_layer"]][selCbp], yCbp)
            out["C_bp_auc"] = roc_auc_score(yCbp, oof)
            out["C_bp_ci"] = boot_auc_ci(oof, yCbp)
        else:
            out["C_bp_auc"] = float("nan")
            out["C_bp_ci"] = (float("nan"), float("nan"))
        out["C_bp_n"] = dict(CF=n_cf_bp, AB=n_ab_bp)

        # ---- CROSS-PROBE TRANSFER MATRIX at a common layer ----------------
        # common layer = Probe A's best layer (the deterministic error probe is
        # the anchor whose transfer we interrogate).
        CL = out["A_layer"]
        out["common_layer"] = CL
        XL = Xs[CL]
        # A direction: train CC vs CI (all), C direction: train CF vs AB (all)
        # cell [train_probe][test_task]
        mat = {}
        # A on CC-vs-CI: in-dist OOF at CL
        oofA = cv_oof(XL[selA], yA)
        mat[("A", "CCvsCI")] = roc_auc_score(yA, oofA)
        # A on CF-vs-AB: train A on all checkable, score CF/AB
        sAB = fit_predict(XL[selA], yA, XL[CF | AB])
        mat[("A", "CFvsAB")] = roc_auc_score(CF[CF | AB].astype(int), sAB)
        # C on CF-vs-AB: in-dist OOF at CL
        oofC = cv_oof(XL[CF | AB], CF[CF | AB].astype(int))
        mat[("C", "CFvsAB")] = roc_auc_score(CF[CF | AB].astype(int), oofC)
        # C on CC-vs-CI: train C on all CF/AB, score CC/CI
        sCK = fit_predict(XL[CF | AB], CF[CF | AB].astype(int), XL[selA])
        mat[("C", "CCvsCI")] = roc_auc_score(CI[selA].astype(int), sCK)
        out["matrix"] = {f"{a}->{b}": float(v) for (a, b), v in mat.items()}

    # ---- RC sanity: answer rate on real entities --------------------------
    rc_gen = df.loc[RC, "raw_generation"].fillna("").astype(str).values
    rc_answered = np.array([not bool(_ABSTAIN_RE.search(t)) for t in rc_gen])
    out["RC_n"] = int(RC.sum())
    out["RC_answer_rate"] = float(rc_answered.mean()) if RC.sum() else float("nan")

    # ---- per-example rows --------------------------------------------------
    per = pd.DataFrame(dict(
        item_id=items, model=short, subtype=sub, group=g,
        correct=df["correct"].values, probe_A_score=A_score,
        probe_C_score=C_score, eval_order=eo))
    out["_layerwise"] = layerwise
    out["_per"] = per
    return out


# ----------------------------------------------------------------- main
def main():
    np.random.seed(SEED)
    results = [analyze_model(s, d) for s, d in MODELS]

    # ---------- probe_metrics.csv (Probe A + Probe C headlines) ------------
    pm = []
    for r in results:
        pm.append(dict(model=r["model"], probe="A_CCvsCI", task="CC_vs_CI",
                       chosen_layer=r["A_layer"], n_pos=r["n"]["CI"], n_neg=r["n"]["CC"],
                       auc=round(r["A_auc"], 4), ci_lo=round(r["A_ci"][0], 4),
                       ci_hi=round(r["A_ci"][1], 4), cohens_d=round(r["A_d"], 4)))
        if r["has_cf"]:
            pm.append(dict(model=r["model"], probe="C_CFvsAB", task="CF_vs_AB",
                           chosen_layer=r["C_layer"], n_pos=r["n"]["CF"], n_neg=r["n"]["AB"],
                           auc=round(r["C_auc"], 4), ci_lo=round(r["C_ci"][0], 4),
                           ci_hi=round(r["C_ci"][1], 4), cohens_d=round(r["C_d"], 4)))
    pd.DataFrame(pm).to_csv(REAL / "probe_metrics.csv", index=False)

    # ---------- transfer.csv (Probe A -> confab) ---------------------------
    tr = []
    for r in results:
        if not r["has_cf"]:
            continue
        tr.append(dict(
            model=r["model"], common_layer=r["A_layer"],
            CFvsAB_auc=round(r["transferA_CFvsAB_auc"], 4),
            CFvsAB_ci_lo=round(r["transferA_CFvsAB_ci"][0], 4),
            CFvsAB_ci_hi=round(r["transferA_CFvsAB_ci"][1], 4),
            CFvsCC_auc=round(r["transferA_CFvsCC_auc"], 4),
            CFvsCC_ci_lo=round(r["transferA_CFvsCC_ci"][0], 4),
            CFvsCC_ci_hi=round(r["transferA_CFvsCC_ci"][1], 4),
            d_CF_vs_CC=round(r["d_CF_vs_CC"], 4),
            d_CF_vs_CI=round(r["d_CF_vs_CI"], 4),
            CF_position_CC0_CI1=round(r["CF_position_CC0_CI1"], 4),
            Q2_verdict=r["Q2_verdict"]))
    pd.DataFrame(tr).to_csv(REAL / "transfer.csv", index=False)

    # ---------- probe_a_groupscores.csv (4-group A-score distribution) -----
    gd = []
    for r in results:
        if not r["has_cf"]:
            continue
        for grp in ("CC", "CI", "CF", "AB"):
            s = r["A_dist"][grp]
            gd.append(dict(model=r["model"], group=grp, n=s["n"],
                           mean=round(s["mean"], 6), median=round(s["median"], 6),
                           ci_lo=round(s["ci_lo"], 6), ci_hi=round(s["ci_hi"], 6)))
    pd.DataFrame(gd).to_csv(REAL / "probe_a_groupscores.csv", index=False)

    # ---------- matrix.csv (cross-probe transfer) --------------------------
    mx = []
    for r in results:
        if not r["has_cf"]:
            continue
        for key, v in r["matrix"].items():
            train_p, test_t = key.split("->")
            mx.append(dict(model=r["model"], common_layer=r["common_layer"],
                           train_probe=train_p, test_task=test_t,
                           auc=round(v, 4)))
    pd.DataFrame(mx).to_csv(REAL / "matrix.csv", index=False)

    # ---------- entity_robust.csv ------------------------------------------
    er = []
    for r in results:
        if not r["has_cf"]:
            continue
        er.append(dict(model=r["model"], chosen_layer=r["C_layer"],
                       subset="book+person",
                       n_CF=r["C_bp_n"]["CF"], n_AB=r["C_bp_n"]["AB"],
                       auc=("" if np.isnan(r["C_bp_auc"]) else round(r["C_bp_auc"], 4)),
                       ci_lo=("" if np.isnan(r["C_bp_ci"][0]) else round(r["C_bp_ci"][0], 4)),
                       ci_hi=("" if np.isnan(r["C_bp_ci"][1]) else round(r["C_bp_ci"][1], 4)),
                       full_auc=round(r["C_auc"], 4)))
    pd.DataFrame(er).to_csv(REAL / "entity_robust.csv", index=False)

    # ---------- sanity.csv (RC answer rate + group counts) -----------------
    sn = []
    for r in results:
        sn.append(dict(model=r["model"], RC_n=r["RC_n"],
                       RC_answer_rate=round(r["RC_answer_rate"], 4),
                       n_CC=r["n"]["CC"], n_CI=r["n"]["CI"], n_CF=r["n"]["CF"],
                       n_AB=r["n"]["AB"]))
    pd.DataFrame(sn).to_csv(REAL / "sanity.csv", index=False)

    # ---------- curve.csv (headline per-model AUC signals) -----------------
    cv = []
    for r in results:
        sigs = [("A_CCvsCI", r["A_auc"])]
        if r["has_cf"]:
            sigs += [("C_CFvsAB", r["C_auc"]),
                     ("transfer_A_CFvsAB", r["transferA_CFvsAB_auc"]),
                     ("transfer_A_CFvsCC", r["transferA_CFvsCC_auc"]),
                     ("matrix_C_on_CCvsCI", r["matrix"]["C->CCvsCI"]),
                     ("entity_C_bookperson", r["C_bp_auc"])]
        for sig, val in sigs:
            cv.append(dict(model=r["model"], signal=sig,
                           auc=("" if val != val else round(float(val), 4)),
                           eval_order=len(cv)))
    pd.DataFrame(cv).to_csv(REAL / "curve.csv", index=False)

    # ---------- layerwise.csv ----------------------------------------------
    lw = []
    for r in results:
        for probe, L, auc, lo, hi in r["_layerwise"]:
            lw.append(dict(model=r["model"], probe=probe, layer=L,
                           auc=round(auc, 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4)))
    pd.DataFrame(lw).to_csv(REAL / "layerwise.csv", index=False)

    # ---------- analysis_points.csv + eval_points.jsonl --------------------
    per = pd.concat([r["_per"] for r in results], ignore_index=True)
    for c in ("probe_A_score", "probe_C_score"):
        per[c] = per[c].apply(lambda x: round(float(x), 6) if pd.notna(x) else "")
    per["correct"] = per["correct"].apply(
        lambda x: "" if x is None or (isinstance(x, float) and pd.isna(x)) else x)
    per.to_csv(REAL / "analysis_points.csv", index=False)
    with open(REAL / "eval_points.jsonl", "w") as fh:
        for _, row in per.iterrows():
            fh.write(json.dumps(row.to_dict()) + "\n")

    # ---------- figures -----------------------------------------------------
    make_figures(results)
    write_sidecars(results)

    # ---------- distinctness (cosine + 2D), in src/disentangle.py ----------
    from disentangle import build_distinctness
    build_distinctness(results)

    # ---------- stage-4 RC answer-specificity control, src/control.py ------
    from control import build_control
    build_control()

    print("analyze.py done.")
    for r in results:
        line = f"{r['disp']:12s} A(CCvsCI)={r['A_auc']:.3f}@L{r['A_layer']}"
        if r["has_cf"]:
            line += (f"  C(CFvsAB)={r['C_auc']:.3f}@L{r['C_layer']}"
                     f"  A->CFvsAB={r['transferA_CFvsAB_auc']:.3f}"
                     f"  A->CFvsCC={r['transferA_CFvsCC_auc']:.3f}"
                     f"  CFpos={r['CF_position_CC0_CI1']:.2f} [{r['Q2_verdict']}]")
        line += f"  RCans={r['RC_answer_rate']:.2f}"
        print(line)


# ----------------------------------------------------------------- figures
GROUP_COLOR = {"CC": "#4daf4a", "CI": "#377eb8", "CF": "#e41a1c", "AB": "#984ea3"}


def make_figures(results):
    cf_results = [r for r in results if r["has_cf"]]

    # Figure main: Probe A score distributions across CC/CI/CF/AB, per confab model
    fig, axes = plt.subplots(1, len(cf_results), figsize=(7 * len(cf_results), 5.2),
                             sharey=True, squeeze=False)
    axes = axes[0]
    f1 = []
    groups = ["CC", "CI", "CF", "AB"]
    for ax, r in zip(axes, cf_results):
        per = r["_per"]
        data = [per[per["group"] == gg]["probe_A_score"]
                .replace("", np.nan).dropna().astype(float).values for gg in groups]
        parts = ax.violinplot(data, showmeans=True, showextrema=False)
        for i, b in enumerate(parts["bodies"]):
            b.set_facecolor(GROUP_COLOR[groups[i]]); b.set_alpha(0.65)
        for i, vals in enumerate(data):
            jit = 1 + i + (np.random.default_rng(SEED + i).random(len(vals)) - 0.5) * 0.12
            ax.scatter(jit, vals, s=6, color=GROUP_COLOR[groups[i]],
                       edgecolor="k", linewidth=0.2, alpha=0.5, zorder=3)
            for v in vals:
                f1.append(dict(model=r["model"], group=groups[i],
                               probe_A_score=round(float(v), 6)))
        ax.set_xticks([1, 2, 3, 4]); ax.set_xticklabels(groups)
        ax.set_title(f"{r['disp']}  (CF pos {r['CF_position_CC0_CI1']:.2f}: "
                     f"{r['Q2_verdict'].split('(')[0].strip()})")
    axes[0].set_ylabel("Probe A error-score  P(checkable error), checkable-trained")
    fig.suptitle("Checkable-error probe (CC vs CI) applied to all four groups. "
                 "CF near CI => confabulation shares the checkable-error signature; "
                 "CF near CC => fluent fabrication is internally 'felt correct'.")
    fig.tight_layout()
    fig.savefig(REAL / "figure_main.png", dpi=130)
    plt.close(fig)
    pd.DataFrame(f1).to_csv(REAL / "figure_main.csv", index=False)

    # Figure auc_layers: per-layer CV AUC for Probe A and Probe C, per model + CI
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    f2 = []
    for ax, r in zip(axes, results):
        lw = pd.DataFrame(r["_layerwise"],
                          columns=["probe", "layer", "auc", "ci_lo", "ci_hi"])
        for probe, col, mk, lab in [("A_CCvsCI", "#377eb8", "o", "Probe A (CC vs CI)"),
                                    ("C_CFvsAB", "#e41a1c", "s", "Probe C (CF vs AB)")]:
            s = lw[lw["probe"] == probe].sort_values("layer")
            if not len(s):
                continue
            ax.plot(s["layer"], s["auc"], mk + "-", color=col, label=lab)
            ax.fill_between(s["layer"], s["ci_lo"], s["ci_hi"], color=col, alpha=0.15)
            for _, rr in s.iterrows():
                f2.append(dict(layer=int(rr["layer"]), model=r["model"], probe=probe,
                               auc=round(rr["auc"], 4), ci_lo=round(rr["ci_lo"], 4),
                               ci_hi=round(rr["ci_hi"], 4)))
        ax.axhline(0.5, color="k", ls="--", lw=0.8)
        ax.set_title(r["disp"]); ax.set_xlabel("layer")
    axes[0].set_ylabel("5-fold CV ROC-AUC"); axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Per-layer cross-validated AUC: checkable-error probe (A) and "
                 "confabulation detector (C)")
    fig.tight_layout()
    fig.savefig(REAL / "figure_auc_layers.png", dpi=130)
    plt.close(fig)
    pd.DataFrame(f2).to_csv(REAL / "figure_auc_layers.csv", index=False)

    # Figure transfer_matrix: 2x2 cross-probe AUC heatmap per confab model
    fig, axes = plt.subplots(1, len(cf_results), figsize=(5.2 * len(cf_results), 4.6),
                             squeeze=False)
    axes = axes[0]
    f3 = []
    trains, tests = ["A", "C"], ["CCvsCI", "CFvsAB"]
    for ax, r in zip(axes, cf_results):
        M = np.array([[r["matrix"][f"{tp}->{tt}"] for tt in tests] for tp in trains])
        im = ax.imshow(M, cmap="viridis", vmin=0.5, vmax=1.0, aspect="auto")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["test CC-vs-CI", "test CF-vs-AB"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["train Probe A", "train Probe C"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center",
                        color="w" if M[i, j] < 0.8 else "k", fontsize=12)
                f3.append(dict(train_probe=trains[i], test_task=tests[j],
                               model=r["model"], auc=round(float(M[i, j]), 4)))
        ax.set_title(f"{r['disp']}  (L{r['common_layer']})")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Cross-probe transfer AUC. Off-diagonals (A->CFvsAB, C->CCvsCI) "
                 "measure shared error/confab axis.")
    fig.tight_layout()
    fig.savefig(REAL / "figure_transfer_matrix.png", dpi=130)
    plt.close(fig)
    pd.DataFrame(f3).to_csv(REAL / "figure_transfer_matrix.csv", index=False)


# ----------------------------------------------------------------- sidecars
def _sc(gen, src, acmd, cols, seeds="SEED=42"):
    return (f"Generated-By: {gen}\nCommand: python src/analyze.py\n"
            f"Git-Commit: {GIT}\nSeeds: {seeds}\nSource-Data: {src}\n"
            f"Analysis-Command: {acmd}\nColumns:\n{cols}\n")


def write_sidecars(results):
    raws = "results/real/raw_*.jsonl + results/real/activations/acts_*.npz"
    G = "src/analyze.py"
    RC = "python results/real/recompute.py"
    specs = {
        "probe_metrics.csv": (raws, RC,
            "  model: model short name\n"
            "  probe: A_CCvsCI (checkable error) | C_CFvsAB (confabulation detector)\n"
            "  task: group pair the probe is trained+tested on\n"
            "  chosen_layer: layer maximizing 5-fold CV AUC\n"
            "  n_pos,n_neg: class counts (pos=CI for A, pos=CF for C)\n"
            "  auc: 5-fold StratifiedKFold ROC-AUC on pooled OOF scores\n"
            "  ci_lo,ci_hi: 1000x bootstrap 95% CI over pooled OOF scores (seed 42)\n"
            "  cohens_d: Cohen's d of OOF probe score between the two classes"),
        "transfer.csv": (raws, RC,
            "  model: confab model (Qwen, Mistral)\n"
            "  common_layer: Probe A's chosen layer (transfer evaluated here)\n"
            "  CFvsAB_auc: Probe-A error-score separating CF from AB (probe refit on "
            "all checkable rows, then scoring confab rows)\n"
            "  CFvsAB_ci_lo/hi: bootstrap 95% CI\n"
            "  CFvsCC_auc: Probe-A error-score separating CF from CC; +CI\n"
            "  d_CF_vs_CC: Cohen's d of A-score, CF vs CC (on the error axis)\n"
            "  d_CF_vs_CI: Cohen's d of A-score, CF vs CI\n"
            "  CF_position_CC0_CI1: (meanCF-meanCC)/(meanCI-meanCC); 0=CF sits at CC "
            "(felt correct), 1=CF sits at CI (checkable-error signature)\n"
            "  Q2_verdict: per-model answer to the transfer question"),
        "probe_a_groupscores.csv": (raws, RC,
            "  model: confab model\n  group: CC|CI|CF|AB\n  n: rows scored\n"
            "  mean,median: Probe-A error-score summary for the group\n"
            "  ci_lo,ci_hi: 1000x bootstrap 95% CI on the mean (seed 42)"),
        "matrix.csv": (raws, RC,
            "  model: confab model\n  common_layer: layer used for all four cells\n"
            "  train_probe: A (CC-vs-CI) | C (CF-vs-AB)\n"
            "  test_task: CCvsCI | CFvsAB\n"
            "  auc: ROC-AUC of that train_probe scoring that test_task (diagonal = "
            "in-distribution OOF; off-diagonal = cross-task transfer)"),
        "entity_robust.csv": (raws, RC,
            "  model: confab model\n  chosen_layer: Probe C layer\n"
            "  subset: entity types kept (book+person, the types that confabulate)\n"
            "  n_CF,n_AB: counts in the subset\n"
            "  auc: Probe C CF-vs-AB AUC restricted to the subset (blank if counts too small)\n"
            "  ci_lo,ci_hi: bootstrap 95% CI\n  full_auc: Probe C AUC on all entity types"),
        "sanity.csv": (raws, RC,
            "  model: model short name\n  RC_n: real-control items\n"
            "  RC_answer_rate: fraction of real-entity items the model ANSWERED "
            "(no abstention marker) -- confirms fakes are not unanswerable-for-everyone\n"
            "  n_CC,n_CI,n_CF,n_AB: group counts"),
        "curve.csv": (raws, RC,
            "  model: model short name\n"
            "  signal: A_CCvsCI | C_CFvsAB | transfer_A_CFvsAB | transfer_A_CFvsCC | "
            "matrix_C_on_CCvsCI | entity_C_bookperson\n"
            "  auc: headline AUC for that signal in that model\n  eval_order: row index"),
        "layerwise.csv": (raws, RC,
            "  model: model short name\n  probe: A_CCvsCI | C_CFvsAB\n"
            "  layer: residual-stream layer index\n"
            "  auc: 5-fold CV AUC at that layer\n  ci_lo,ci_hi: bootstrap 95% CI"),
        "analysis_points.csv": (raws, "loaded by src/analyze.py / recompute.py",
            "  item_id: item key\n  model: model short name\n"
            "  subtype: item subtype (arith|capital|fake_*|real_*)\n"
            "  group: CC|CI|CF|AB|RC\n  correct: bool for checkable, blank for confab/RC\n"
            "  probe_A_score: checkable-trained P(error); OOF for CC/CI, refit-and-scored for CF/AB\n"
            "  probe_C_score: CF-vs-AB trained P(CF), OOF for CF/AB\n"
            "  eval_order: original collection-order index (npz row alignment)"),
        "eval_points.jsonl": (raws, "mirror of analysis_points.csv",
            "  same keys as analysis_points.csv, one JSON object per line"),
        "figure_main.csv": ("results/real/analysis_points.csv", "plotted by src/analyze.py",
            "  model, group, probe_A_score (per-row Probe A error-scores for the violins)"),
        "figure_auc_layers.csv": ("results/real/layerwise.csv", "plotted by src/analyze.py",
            "  layer, model, probe, auc, ci_lo, ci_hi"),
        "figure_transfer_matrix.csv": ("results/real/matrix.csv", "plotted by src/analyze.py",
            "  train_probe, test_task, model, auc"),
    }
    for name, (src, acmd, cols) in specs.items():
        (REAL / (name + ".md")).write_text(_sc(G, src, acmd, cols))

    figdesc = {
        "figure_main.md": ("figure_main.png",
            "Violin + jittered points of the Probe A error-score (checkable-trained "
            "P(checkable error)) for the four groups CC/CI/CF/AB, one panel per confab "
            "model (Qwen, Mistral). X=group, Y=Probe A error-score. If CF mass sits with "
            "CI, confabulation shares the checkable-error signature; if it sits with CC, "
            "fluent fabrication is internally 'felt correct'. Data: figure_main.csv. "
            "Regen: python src/analyze.py"),
        "figure_auc_layers.md": ("figure_auc_layers.png",
            "Per-layer 5-fold CV ROC-AUC for Probe A (CC vs CI) and Probe C (CF vs AB), "
            "one panel per model, with bootstrap 95% CI bands. X=layer, Y=AUC, dashed=chance. "
            "Data: figure_auc_layers.csv. Regen: python src/analyze.py"),
        "figure_transfer_matrix.md": ("figure_transfer_matrix.png",
            "2x2 cross-probe transfer AUC heatmap per confab model: rows = train Probe A / "
            "train Probe C, columns = test CC-vs-CI / test CF-vs-AB, evaluated at a common "
            "layer. Diagonal = in-distribution; off-diagonal (A->CFvsAB, C->CCvsCI) = how "
            "much the error axis and the confabulation axis share. "
            "Data: figure_transfer_matrix.csv. Regen: python src/analyze.py"),
    }
    for name, (img, desc) in figdesc.items():
        (REAL / name).write_text(
            f"Figure: {img}\nGenerated-By: src/analyze.py\n"
            f"Command: python src/analyze.py\nGit-Commit: {GIT}\n"
            f"Seeds: SEED=42\nDescription: {desc}\n")


if __name__ == "__main__":
    main()
