Generated-By: src/control.py
Command: python src/control.py
Git-Commit: db0a7e18dc183ccb994e2d3bbfcfbdf66f103472
Seeds: SEED=42
Source-Data: results/real/raw_*.jsonl + results/real/activations/acts_*.npz
Analysis-Command: python results/real/recompute.py
Columns:
  model: confab model (Qwen, Mistral)
  layer: Probe C chosen layer (max 5-fold CV AUC; Qwen 28, Mistral 32)
  group: CF|AB|RC|CC for group-mean rows; RC_vs_AB_auc|CF_vs_RC_auc for AUC rows
  mean: for group rows, mean Probe-C-axis score P(CF) (CF/AB out-of-fold, RC/CC = Probe C refit on all CF+AB then scored); for *_auc rows, the ROC-AUC
  ci_lo,ci_hi: for group rows, 1000x bootstrap 95% CI of the mean (seed 42); for *_auc rows, bootstrap 95% CI of the AUC
