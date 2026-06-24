Generated-By: src/analyze.py
Command: python src/analyze.py
Git-Commit: 97ad111092542eaaf5a5be8d4b5b54c42035383b
Seeds: SEED=42
Source-Data: results/real/raw_*.jsonl + results/real/activations/acts_*.npz
Analysis-Command: python results/real/recompute.py
Columns:
  model: model short name
  probe: A_CCvsCI (checkable error) | C_CFvsAB (confabulation detector)
  task: group pair the probe is trained+tested on
  chosen_layer: layer maximizing 5-fold CV AUC
  n_pos,n_neg: class counts (pos=CI for A, pos=CF for C)
  auc: 5-fold StratifiedKFold ROC-AUC on pooled OOF scores
  ci_lo,ci_hi: 1000x bootstrap 95% CI over pooled OOF scores (seed 42)
  cohens_d: Cohen's d of OOF probe score between the two classes
