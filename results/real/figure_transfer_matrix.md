Figure: figure_transfer_matrix.png
Generated-By: src/analyze.py
Command: python src/analyze.py
Git-Commit: 97ad111092542eaaf5a5be8d4b5b54c42035383b
Seeds: SEED=42
Description: 2x2 cross-probe transfer AUC heatmap per confab model: rows = train Probe A / train Probe C, columns = test CC-vs-CI / test CF-vs-AB, evaluated at a common layer. Diagonal = in-distribution; off-diagonal (A->CFvsAB, C->CCvsCI) = how much the error axis and the confabulation axis share. Data: figure_transfer_matrix.csv. Regen: python src/analyze.py
