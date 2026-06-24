Generated-By: src/analyze.py
Command: python src/analyze.py
Git-Commit: 97ad111092542eaaf5a5be8d4b5b54c42035383b
Seeds: SEED=42
Source-Data: results/real/raw_*.jsonl + results/real/activations/acts_*.npz
Analysis-Command: python results/real/recompute.py
Columns:
  model: confab model
  chosen_layer: Probe C layer
  subset: entity types kept (book+person, the types that confabulate)
  n_CF,n_AB: counts in the subset
  auc: Probe C CF-vs-AB AUC restricted to the subset (blank if counts too small)
  ci_lo,ci_hi: bootstrap 95% CI
  full_auc: Probe C AUC on all entity types
