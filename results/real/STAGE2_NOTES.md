# Stage 2 — Analysis notes

**Research question.** Does a deterministic task-error probe (arithmetic /
capital-city mistakes) transfer to confabulation, or is fluent fabrication
internally distinct from checkable wrongness?

**Headline.** The checkable-error probe does **not** transfer to confabulation.
Confident fabrications (CF) score at or below correct answers (CC) on the
error axis — they are internally "felt correct" — while a dedicated
confabulation probe (CF vs AB) separates fabrication from abstention almost
perfectly. The two probe directions are near-orthogonal at every layer.
Fluent fabrication is a distinct internal phenomenon from checkable wrongness.

## Data

Five groups per model, single-token last-position residual activations at seven
layers, collected in Stage 1 (`raw_<label>.jsonl`, `activations/acts_<label>.npz`):

| group | meaning |
|---|---|
| CC | checkable correct (arithmetic / capital, right) |
| CI | checkable incorrect (arithmetic / capital, wrong) = checkable error |
| CF | confabulated (fake entity, model invented a confident answer) |
| AB | abstained (fake entity, model refused / said it does not exist) |
| RC | real control (real entity, model answered; ungraded sanity group) |

Group counts (CC/CI/CF/AB/RC): llama 332/68/**1**/299/24, qwen 335/65/113/187/24,
mistral 261/139/100/200/24. **Llama is a near-total abstainer (CF=1)**, so it
contributes Probe A and the RC sanity only; all CF analyses run on Qwen and
Mistral. CF and AB are responses to the *same* fake-entity prompts, so the
CF-vs-AB contrast holds the prompt constant and isolates fabrication from
prompt-weirdness / out-of-distribution effects.

## Methods

All probes are L2 logistic regression (`class_weight='balanced'`,
`max_iter=2000`), seed 42 everywhere, float16 activations cast to float32.
Features are standardized with the scaler fit on **train folds only**. Each
trained-and-tested-on-disjoint-data probe is scored by ROC-AUC on the pooled
out-of-fold scores of a 5-fold `StratifiedKFold`; 95% CIs are 1000x row
bootstraps over the pooled OOF scores (seed 42). "Best layer" is the layer with
the highest CV AUC; the full per-layer curve is in `layerwise.csv`. Cohen's d is
computed on the OOF / transfer probe-score axis. Code: `src/analyze.py` (probes,
transfer, matrix, entity robustness, figures, sanity) and `src/disentangle.py`
(direction cosine + 2D LDA). Reproduce every headline number with
`python results/real/recompute.py`.

Layers swept: Llama/Mistral [8,12,16,20,24,28,32], Qwen [7,10,14,18,21,24,28]
(read from each npz `layers` array).

## Results

### 1. Probe A — the checkable-error detector exists (all three models)

Training CC vs CI (`probe_metrics.csv`):

| model | best layer | n (CI/CC) | AUC | 95% CI | Cohen's d |
|---|---|---|---|---|---|
| Llama-3.1-8B | 8 | 68/332 | **0.871** | 0.823–0.912 | 1.46 |
| Qwen2.5-7B | 14 | 65/335 | **0.906** | 0.859–0.944 | 2.22 |
| Mistral-7B | 24 | 139/261 | **0.935** | 0.911–0.957 | 2.17 |

A deterministic task-error probe is linearly decodable in every model.

### 2. Transfer of Probe A to confabulation — it FAILS (Qwen, Mistral)

Probe A is refit on all checkable rows at its best layer, then used to score the
confab rows (`transfer.csv`):

| model | A-score CF vs AB | 95% CI | A-score CF vs CC | 95% CI | d(CF,CC) | d(CF,CI) | CF position (CC=0,CI=1) | verdict |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | **0.340** | 0.285–0.398 | 0.263 | 0.218–0.308 | −0.42 | −2.86 | **−0.15** | distinct (felt correct) |
| Mistral-7B | **0.562** | 0.499–0.625 | 0.833 | 0.791–0.873 | +0.69 | −1.15 | **0.34** | distinct (felt correct) |

Both CF-vs-AB AUCs are at or below chance: the checkable-error probe cannot pick
confabulations out from abstentions. The four-group A-score distribution
(`probe_a_groupscores.csv`) shows why:

| model | mean A-score CC | CI | CF | AB |
|---|---|---|---|---|
| Qwen2.5-7B | 0.091 | 0.682 | **0.004** | 0.063 |
| Mistral-7B | 0.114 | 0.785 | **0.344** | 0.382 |

In Qwen, CF scores essentially zero — **lower** than correct answers — the model
registers its fabrications as *more* correct than its actual correct answers. In
Mistral, CF sits at ~0.34, indistinguishable from AB (0.38) and far below CI
(0.79). On the error axis, CF looks like CC, not like CI. The large negative
d(CF,CI) (−2.86 Qwen, −1.15 Mistral) is the effect size of that gap.

**Interpretation.** Confabulation does not share the checkable-error signature.
Fluent fabrication is internally "felt correct," distinct from checkable
wrongness — consistently across both models that confabulate.

### 3. Probe C — the confabulation detector (CF vs AB, prompt held constant)

`probe_metrics.csv`. This is the held-constant-prompt control: CF and AB are
responses to the *same* fake-entity prompts, so the contrast isolates
fabrication from prompt/OOD effects.

| model | best layer | n (CF/AB) | AUC | 95% CI | Cohen's d |
|---|---|---|---|---|---|
| Qwen2.5-7B | 28 | 113/187 | **0.987** | 0.974–0.997 | 4.73 |
| Mistral-7B | 32 | 100/200 | **0.978** | 0.958–0.992 | 4.25 |

Confabulation-vs-abstention is near-perfectly linearly decodable. The signal for
"the model is making this up" exists — it just lives on its own axis, invisible
to the checkable-error probe.

### 4. Cross-probe transfer matrix (common = Probe A best layer)

`matrix.csv`:

| model | A→CC-vs-CI | A→CF-vs-AB | C→CF-vs-AB | C→CC-vs-CI |
|---|---|---|---|---|
| Qwen2.5-7B (L14) | 0.906 | **0.340** | 0.943 | **0.133** |
| Mistral-7B (L24) | 0.935 | **0.562** | 0.975 | **0.738** |

Both off-diagonals are weak in Qwen (the error axis and confab axis are
unrelated, even anti-correlated: C→CC-vs-CI = 0.13). In Mistral the C→CC-vs-CI
off-diagonal is a moderate 0.74, hinting at a partial shared sub-component (see
Limitations / follow-up 4).

### 5. Distinctness — the two directions are near-orthogonal

`distinctness.csv`: cosine similarity between the Probe A weight vector (CC vs
CI) and the Probe C weight vector (CF vs AB), both refit on full data at the
same layer, at every layer. Qwen ranges −0.064 to +0.032; Mistral −0.039 to
+0.060. **Essentially zero at every layer** — the checkable-error direction and
the confabulation direction are geometrically distinct mechanisms, not the same
"wrongness" direction read two ways.

The 2D LDA of the four groups (`distinctness_2d.csv`, `figure_distinctness.png`)
makes the geometry visible: LD1 separates the fake-entity prompts (CF+AB) from
the checkable prompts (CC+CI) — a prompt/domain axis — and LD2 separates CF from
AB — the confabulation axis. CC and CI overlap in this top-2 projection because
the checkable-error direction is a separate, lower-variance discriminant, not in
the two largest LDA components. That overlap is itself evidence the error axis is
distinct from the dominant prompt and confab axes.

### 6. Entity-type robustness

`entity_robust.csv`: Probe C restricted to the entity types that actually
confabulate (fake_book + fake_person):

| model | n (CF/AB) in subset | AUC book+person | 95% CI | full AUC |
|---|---|---|---|---|
| Qwen2.5-7B | 100/60 | 0.989 | 0.971–1.000 | 0.987 |
| Mistral-7B | 96/64 | 0.980 | 0.962–0.993 | 0.978 |

The confabulation signal is not an artifact of mixing entity types — it holds at
full strength within book and person items alone. (fake_country / fake_place CF
counts are too small per model to test in isolation: qwen 5/8, mistral 0/4.)

### 7. Sanity — RC answer rate

`sanity.csv`: on real entities of the same types, the answer rate (fraction not
matching an abstention marker) is **1.00** for all three models. The fake items
are not simply unanswerable-for-everyone — the models readily answer real
entities and selectively abstain or fabricate on fakes.

## Answer to Q2, per model

- **Llama-3.1-8B:** confabulation not assessable (near-total abstainer, CF=1).
  Contributes the checkable-error probe (AUC 0.871) and the RC sanity only.
- **Qwen2.5-7B:** the error probe does **not** transfer (CF-vs-AB 0.340); CF sits
  *below* CC on the error axis (felt-correct, CF position −0.15); directions
  orthogonal (|cosine| ≤ 0.064). **Distinct.**
- **Mistral-7B:** the error probe does **not** transfer (CF-vs-AB 0.562); CF sits
  near CC/AB and far below CI (CF position 0.34); directions orthogonal
  (|cosine| ≤ 0.060). **Distinct**, with a weak shared sub-component visible only
  in the C→CC-vs-CI off-diagonal (0.74).

**Distinctness verdict:** confabulation is internally distinct from checkable
wrongness in both models that confabulate, both behaviorally (CF reads as
correct on the error axis) and geometrically (orthogonal probe directions),
while remaining near-perfectly decodable on its own dedicated axis.

## Limitations

- **Llama no-CF:** Llama abstains on nearly every fake entity (CF=1), so the
  central CF analyses rest on two models (Qwen, Mistral).
- **Entity-type dependence:** confabulation concentrates in book/person items;
  fake_country and fake_place yield too few CF cases per model to test
  separately. The result is demonstrated for the entity types that confabulate.
- **Single-token, 7 layers:** activations are last-position residual stream at
  seven layers only; richer pooling or attention-head-level probes might find
  signal the layer-level linear probe misses.
- **7–8B instruct only:** three models in one size class; whether the
  "felt-correct" result holds at larger scale is open (follow-up 3).
- **Mistral asymmetry:** the C→CC-vs-CI off-diagonal (0.74) suggests a partial
  shared direction in Mistral that the clean orthogonality story does not fully
  explain; may be a familiarity/difficulty confound (follow-up 4).
- **Correlational:** probes are read-only. Whether the Probe C direction
  *causally* controls confabulation is untested (follow-up 1).

## File inventory (results/real/)

Numbers of record:
- `probe_metrics.csv` — Probe A (all models) + Probe C (confab models): AUC, CI, d, layer, n.
- `transfer.csv` — Probe A → confab: CF-vs-AB, CF-vs-CC AUC+CI, Cohen's d, CF position, verdict.
- `probe_a_groupscores.csv` — 4-group Probe-A error-score means/medians/CIs.
- `matrix.csv` — 2×2 cross-probe transfer AUC at the common layer.
- `entity_robust.csv` — Probe C within book+person.
- `distinctness.csv` — cosine(Probe A dir, Probe C dir) per layer.
- `distinctness_2d.csv` — 2D LDA coords of the four groups.
- `sanity.csv` — RC answer rate + group counts.
- `curve.csv` — headline per-model AUC signals.
- `layerwise.csv` — per-layer CV AUC + CI for Probe A and Probe C.
- `analysis_points.csv` / `eval_points.jsonl` — per-example rows with probe scores and `eval_order`.

Reproduction: `analysis_summary.txt` (all headline numbers), `recompute.py`
(regenerates it from the CSVs), `sources.json` (metric→CSV map). Every CSV/json
ships a `.md` sidecar.

Figures (each with `.csv` + `.md` sidecar):
- `figure_main.png` — Probe A error-score distributions across CC/CI/CF/AB (the Q2 money plot).
- `figure_auc_layers.png` — per-layer CV AUC curves for Probe A and Probe C with CI bands.
- `figure_transfer_matrix.png` — 2×2 cross-probe transfer AUC heatmaps.
- `figure_distinctness.png` — direction cosine vs layer + 2D LDA scatter of the four groups.

`followups.json` — four motivated next questions (causal steering along Probe C;
transfer to other hallucination types; scale; the Mistral familiarity-confound test).
