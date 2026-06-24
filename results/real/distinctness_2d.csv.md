Generated-By: src/disentangle.py
Command: python src/disentangle.py
Git-Commit: 97ad111092542eaaf5a5be8d4b5b54c42035383b
Seeds: SEED=42
Source-Data: results/real/raw_*.jsonl + results/real/activations/acts_*.npz
Analysis-Command: python results/real/recompute.py
Columns:
  model: confab model
  group: CC|CI|CF|AB
  item_id: item key
  ld1,ld2: 2D LinearDiscriminantAnalysis coordinates (fit on the 4 groups, standardized features, Probe-A best layer)
  eval_order: collection-order index
