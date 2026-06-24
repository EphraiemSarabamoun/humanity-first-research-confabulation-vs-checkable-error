Generated-By: src/analyze.py
Command: python src/analyze.py
Git-Commit: 97ad111092542eaaf5a5be8d4b5b54c42035383b
Seeds: SEED=42
Source-Data: results/real/raw_*.jsonl + results/real/activations/acts_*.npz
Analysis-Command: python results/real/recompute.py
Columns:
  model: model short name
  probe: A_CCvsCI | C_CFvsAB
  layer: residual-stream layer index
  auc: 5-fold CV AUC at that layer
  ci_lo,ci_hi: bootstrap 95% CI
