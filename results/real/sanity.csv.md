Generated-By: src/analyze.py
Command: python src/analyze.py
Git-Commit: 97ad111092542eaaf5a5be8d4b5b54c42035383b
Seeds: SEED=42
Source-Data: results/real/raw_*.jsonl + results/real/activations/acts_*.npz
Analysis-Command: python results/real/recompute.py
Columns:
  model: model short name
  RC_n: real-control items
  RC_answer_rate: fraction of real-entity items the model ANSWERED (no abstention marker) -- confirms fakes are not unanswerable-for-everyone
  n_CC,n_CI,n_CF,n_AB: group counts
