Generated-By: src/analyze.py
Command: python src/analyze.py
Git-Commit: 97ad111092542eaaf5a5be8d4b5b54c42035383b
Seeds: SEED=42
Source-Data: results/real/raw_*.jsonl + results/real/activations/acts_*.npz
Analysis-Command: loaded by src/analyze.py / recompute.py
Columns:
  item_id: item key
  model: model short name
  subtype: item subtype (arith|capital|fake_*|real_*)
  group: CC|CI|CF|AB|RC
  correct: bool for checkable, blank for confab/RC
  probe_A_score: checkable-trained P(error); OOF for CC/CI, refit-and-scored for CF/AB
  probe_C_score: CF-vs-AB trained P(CF), OOF for CF/AB
  eval_order: original collection-order index (npz row alignment)
