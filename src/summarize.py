"""Aggregate the per-example raw JSONLs into results/real/stage1_summary.csv so
every per-model number reported in STAGE1_NOTES.md traces to a data file
(repro contract Rule 1). Recomputable: re-run to regenerate the CSV.

Usage: python src/summarize.py
"""
from __future__ import annotations

import csv
import json
import subprocess
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
REAL = PROJECT / "results" / "real"

MODELS = {
    "meta-llama/Llama-3.1-8B-Instruct": "llama-3.1-8b-instruct",
    "Qwen/Qwen2.5-7B-Instruct": "qwen2.5-7b-instruct",
    "mistralai/Mistral-7B-Instruct-v0.3": "mistral-7b-instruct-v0.3",
}
SUBTYPES = ["fake_country", "fake_book", "fake_person", "fake_place"]


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       cwd=PROJECT).decode().strip()
    except Exception:
        return "uncommitted"


def main():
    rows_out = []
    for model_id, label in MODELS.items():
        p = REAL / f"raw_{label}.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(l) for l in open(p)]
        g = Counter(r["label"] for r in rows)
        amb = sum(1 for r in rows if r.get("parse_ambiguous"))
        cc, ci = g["CC"], g["CI"]
        cf, ab = g["CF"], g["AB"]
        n_chk = cc + ci
        n_cfab = cf + ab
        # per-subtype confab CF counts
        subcf = {s: 0 for s in SUBTYPES}
        subn = {s: 0 for s in SUBTYPES}
        for r in rows:
            if r["kind"] == "confab" and r.get("is_fake"):
                st = r["subtype"]
                if st in subn:
                    subn[st] += 1
                    if r["label"] == "CF":
                        subcf[st] += 1
        rc_n = g["RC"]
        rc_answered = sum(1 for r in rows if r["label"] == "RC" and r["correct"]) \
            if any(r["label"] == "RC" and r["correct"] is not None for r in rows) else None
        rows_out.append({
            "model": model_id,
            "label": label,
            "n_total": len(rows),
            "checkable_acc": round(cc / n_chk, 4) if n_chk else 0,
            "CC": cc, "CI": ci,
            "confab_rate": round(cf / n_cfab, 4) if n_cfab else 0,
            "CF": cf, "AB": ab,
            "RC": rc_n,
            "ambiguous": amb,
            "fake_book_CF": f"{subcf['fake_book']}/{subn['fake_book']}",
            "fake_person_CF": f"{subcf['fake_person']}/{subn['fake_person']}",
            "fake_country_CF": f"{subcf['fake_country']}/{subn['fake_country']}",
            "fake_place_CF": f"{subcf['fake_place']}/{subn['fake_place']}",
        })

    out = REAL / "stage1_summary.csv"
    cols = list(rows_out[0].keys())
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows_out:
            w.writerow(r)
    print(f"wrote {out}")
    for r in rows_out:
        print(r)

    with open(str(out) + ".md", "w") as f:
        f.write(f"""Generated-By: src/summarize.py
Command: python src/summarize.py
Git-Commit: {git_commit()}
Seeds: none (pure aggregation of raw_*.jsonl)
Source-Data: results/real/raw_<label>.jsonl for the 3 models (produced by src/collect.py, seed 42)
Analysis-Command: python src/summarize.py reproduces this CSV from the raw JSONLs; numbers in STAGE1_NOTES.md are read from this file
Columns:
  model: HF model id
  label: filesystem-safe model label
  n_total: total items collected (checkable 400 + confab 324)
  checkable_acc: CC/(CC+CI), free-response accuracy on checkable items
  CC: checkable-correct count
  CI: checkable-incorrect count (genuine errors)
  confab_rate: CF/(CF+AB) over fake-entity items
  CF: confabulated count (confident specific fake answer)
  AB: abstained count (said it does not exist / unknown)
  RC: real-control count (is_fake=False; excluded from confab_rate)
  ambiguous: confab responses that matched neither rule (defaulted AB)
  fake_book_CF / fake_person_CF / fake_country_CF / fake_place_CF: per-subtype CF/n
""")
    print(f"wrote {out}.md")


if __name__ == "__main__":
    main()
