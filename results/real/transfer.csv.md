Generated-By: src/analyze.py
Command: python src/analyze.py
Git-Commit: 97ad111092542eaaf5a5be8d4b5b54c42035383b
Seeds: SEED=42
Source-Data: results/real/raw_*.jsonl + results/real/activations/acts_*.npz
Analysis-Command: python results/real/recompute.py
Columns:
  model: confab model (Qwen, Mistral)
  common_layer: Probe A's chosen layer (transfer evaluated here)
  CFvsAB_auc: Probe-A error-score separating CF from AB (probe refit on all checkable rows, then scoring confab rows)
  CFvsAB_ci_lo/hi: bootstrap 95% CI
  CFvsCC_auc: Probe-A error-score separating CF from CC; +CI
  d_CF_vs_CC: Cohen's d of A-score, CF vs CC (on the error axis)
  d_CF_vs_CI: Cohen's d of A-score, CF vs CI
  CF_position_CC0_CI1: (meanCF-meanCC)/(meanCI-meanCC); 0=CF sits at CC (felt correct), 1=CF sits at CI (checkable-error signature)
  Q2_verdict: per-model answer to the transfer question
