Generated-By: src/disentangle.py
Command: python src/disentangle.py
Git-Commit: 97ad111092542eaaf5a5be8d4b5b54c42035383b
Seeds: SEED=42
Source-Data: results/real/raw_*.jsonl + results/real/activations/acts_*.npz
Analysis-Command: python results/real/recompute.py
Columns:
  model: confab model short name
  layer: residual-stream layer
  cosine_A_C: cosine similarity between the Probe A (CC-vs-CI) and Probe C (CF-vs-AB) standardized logistic-regression weight vectors, both refit on full data at that layer. ~1 => shared wrongness direction; ~0 => geometrically distinct
