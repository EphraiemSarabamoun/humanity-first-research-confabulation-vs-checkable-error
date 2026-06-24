Generated-By: src/analyze.py
Command: python src/analyze.py
Git-Commit: 97ad111092542eaaf5a5be8d4b5b54c42035383b
Seeds: SEED=42
Source-Data: results/real/raw_*.jsonl + results/real/activations/acts_*.npz
Analysis-Command: python results/real/recompute.py
Columns:
  model: model short name
  signal: A_CCvsCI | C_CFvsAB | transfer_A_CFvsAB | transfer_A_CFvsCC | matrix_C_on_CCvsCI | entity_C_bookperson
  auc: headline AUC for that signal in that model
  eval_order: row index
