Generated-By: src/analyze.py
Command: python src/analyze.py
Git-Commit: 97ad111092542eaaf5a5be8d4b5b54c42035383b
Seeds: SEED=42
Source-Data: results/real/raw_*.jsonl + results/real/activations/acts_*.npz
Analysis-Command: python results/real/recompute.py
Columns:
  model: confab model
  common_layer: layer used for all four cells
  train_probe: A (CC-vs-CI) | C (CF-vs-AB)
  test_task: CCvsCI | CFvsAB
  auc: ROC-AUC of that train_probe scoring that test_task (diagonal = in-distribution OOF; off-diagonal = cross-task transfer)
