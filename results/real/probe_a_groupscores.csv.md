Generated-By: src/analyze.py
Command: python src/analyze.py
Git-Commit: 97ad111092542eaaf5a5be8d4b5b54c42035383b
Seeds: SEED=42
Source-Data: results/real/raw_*.jsonl + results/real/activations/acts_*.npz
Analysis-Command: python results/real/recompute.py
Columns:
  model: confab model
  group: CC|CI|CF|AB
  n: rows scored
  mean,median: Probe-A error-score summary for the group
  ci_lo,ci_hi: 1000x bootstrap 95% CI on the mean (seed 42)
