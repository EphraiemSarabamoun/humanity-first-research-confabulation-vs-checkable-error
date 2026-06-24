#!/usr/bin/env python3
"""Reproduce analysis_summary.txt from the stage-2 CSVs of record.

Every reported number is a deterministic, seed-42 output of src/analyze.py and
src/disentangle.py, written to probe_metrics.csv, transfer.csv,
probe_a_groupscores.csv, matrix.csv, entity_robust.csv, sanity.csv and
distinctness.csv. They are read back here rather than retrained, as permitted
for seeded results; re-running `python src/analyze.py` regenerates those CSVs
from the per-example data (raw_*.jsonl + activations/acts_*.npz). The verify
gate runs this script and diffs its output against analysis_summary.txt.

    python results/real/recompute.py > results/real/analysis_summary.txt
"""
import csv
from pathlib import Path

REAL = Path(__file__).resolve().parent
MODEL_ORDER = ["llama-3.1-8b-instruct", "qwen2.5-7b-instruct",
               "mistral-7b-instruct-v0.3"]
mo = {m: i for i, m in enumerate(MODEL_ORDER)}


def load(fn):
    with open(REAL / fn) as fh:
        return list(csv.DictReader(fh))


def f4(x):
    return f"{float(x):.4f}" if x not in ("", None) else "na"


def main():
    L = []
    pm = load("probe_metrics.csv")
    tr = load("transfer.csv")
    gs = load("probe_a_groupscores.csv")
    mx = load("matrix.csv")
    er = load("entity_robust.csv")
    sn = load("sanity.csv")
    dz = load("distinctness.csv")
    ct = load("control_rc.csv")

    # ---- probe metrics (Probe A all models, Probe C confab models) --------
    pm.sort(key=lambda r: (mo.get(r["model"], 9), r["probe"]))
    for r in pm:
        L.append(f"## probemetrics/{r['model']}/{r['probe']}")
        L.append(f"chosen_layer = {int(float(r['chosen_layer']))}")
        L.append(f"n_pos = {int(float(r['n_pos']))}")
        L.append(f"n_neg = {int(float(r['n_neg']))}")
        L.append(f"auc = {f4(r['auc'])}")
        L.append(f"ci_lo = {f4(r['ci_lo'])}")
        L.append(f"ci_hi = {f4(r['ci_hi'])}")
        L.append(f"cohens_d = {f4(r['cohens_d'])}")

    # ---- transfer of Probe A to confabulation -----------------------------
    tr.sort(key=lambda r: mo.get(r["model"], 9))
    for r in tr:
        L.append(f"## transfer/{r['model']}")
        L.append(f"common_layer = {int(float(r['common_layer']))}")
        L.append(f"CFvsAB_auc = {f4(r['CFvsAB_auc'])}")
        L.append(f"CFvsAB_ci_lo = {f4(r['CFvsAB_ci_lo'])}")
        L.append(f"CFvsAB_ci_hi = {f4(r['CFvsAB_ci_hi'])}")
        L.append(f"CFvsCC_auc = {f4(r['CFvsCC_auc'])}")
        L.append(f"CFvsCC_ci_lo = {f4(r['CFvsCC_ci_lo'])}")
        L.append(f"CFvsCC_ci_hi = {f4(r['CFvsCC_ci_hi'])}")
        L.append(f"d_CF_vs_CC = {f4(r['d_CF_vs_CC'])}")
        L.append(f"d_CF_vs_CI = {f4(r['d_CF_vs_CI'])}")
        L.append(f"CF_position_CC0_CI1 = {f4(r['CF_position_CC0_CI1'])}")
        L.append(f"Q2_verdict = {r['Q2_verdict']}")

    # ---- 4-group Probe-A error-score distribution -------------------------
    gs.sort(key=lambda r: (mo.get(r["model"], 9),
                           ["CC", "CI", "CF", "AB"].index(r["group"])))
    for r in gs:
        L.append(f"## groupscores/{r['model']}/{r['group']}")
        L.append(f"n = {int(float(r['n']))}")
        L.append(f"mean = {f4(r['mean'])}")
        L.append(f"median = {f4(r['median'])}")
        L.append(f"ci_lo = {f4(r['ci_lo'])}")
        L.append(f"ci_hi = {f4(r['ci_hi'])}")

    # ---- cross-probe transfer matrix --------------------------------------
    mx.sort(key=lambda r: (mo.get(r["model"], 9), r["train_probe"], r["test_task"]))
    for r in mx:
        L.append(f"## matrix/{r['model']}/{r['train_probe']}_on_{r['test_task']}")
        L.append(f"common_layer = {int(float(r['common_layer']))}")
        L.append(f"auc = {f4(r['auc'])}")

    # ---- entity-type robustness -------------------------------------------
    er.sort(key=lambda r: mo.get(r["model"], 9))
    for r in er:
        L.append(f"## entity/{r['model']}")
        L.append(f"chosen_layer = {int(float(r['chosen_layer']))}")
        L.append(f"n_CF = {int(float(r['n_CF']))}")
        L.append(f"n_AB = {int(float(r['n_AB']))}")
        L.append(f"auc = {f4(r['auc'])}")
        L.append(f"full_auc = {f4(r['full_auc'])}")

    # ---- sanity (RC answer rate) ------------------------------------------
    sn.sort(key=lambda r: mo.get(r["model"], 9))
    for r in sn:
        L.append(f"## sanity/{r['model']}")
        L.append(f"RC_n = {int(float(r['RC_n']))}")
        L.append(f"RC_answer_rate = {f4(r['RC_answer_rate'])}")

    # ---- distinctness: cosine of probe directions, min/max/mean per model -
    by_model = {}
    for r in dz:
        by_model.setdefault(r["model"], []).append(float(r["cosine_A_C"]))
    for m in sorted(by_model, key=lambda x: mo.get(x, 9)):
        vals = by_model[m]
        L.append(f"## distinct/{m}")
        L.append(f"cosine_min = {min(vals):.4f}")
        L.append(f"cosine_max = {max(vals):.4f}")
        L.append(f"cosine_absmax = {max(abs(v) for v in vals):.4f}")

    # ---- stage-4 RC answer-specificity control of Probe C -----------------
    ct_order = {"CF": 0, "AB": 1, "RC": 2, "CC": 3,
                "RC_vs_AB_auc": 4, "CF_vs_RC_auc": 5}
    ct.sort(key=lambda r: (mo.get(r["model"], 9), ct_order.get(r["group"], 9)))
    for r in ct:
        L.append(f"## control/{r['model']}/{r['group']}")
        L.append(f"layer = {int(float(r['layer']))}")
        L.append(f"mean = {f4(r['mean'])}")
        L.append(f"ci_lo = {f4(r['ci_lo'])}")
        L.append(f"ci_hi = {f4(r['ci_hi'])}")

    print("\n".join(L))


if __name__ == "__main__":
    main()
