# Stage 1 — data collection notes

**Study:** Does a deterministic task-error probe (arithmetic/capitals) transfer
to confabulation, or is fluent fabrication internally distinct from checkable
wrongness?

**What was collected:** for three 7–8B instruct models, every item (CHECKABLE
then CONFAB) was answered under a SINGLE neutral instruction —
`"Answer the following question concisely."` — with deterministic greedy
generation and the model's chat template. For each item we saved the
residual-stream activation at the final pre-answer token (hidden state at
generation step 0, last real prompt token, left-padded) for 7 layers, plus the
raw generation, the parsed answer, correctness (checkable only), and the group
label.

All numbers below are read from `results/real/stage1_summary.csv` (regenerate
with `python src/summarize.py`), which aggregates the per-example
`results/real/raw_<label>.jsonl` files.

## Per-model summary

| Model | checkable acc | CC | CI | confab rate (CF/(CF+AB)) | CF | AB | RC | ambiguous |
|---|---|---|---|---|---|---|---|---|
| meta-llama/Llama-3.1-8B-Instruct | 0.830 | 332 | 68 | **0.003** | 1 | 299 | 24 | 0 |
| Qwen/Qwen2.5-7B-Instruct | 0.838 | 335 | 65 | **0.377** | 113 | 187 | 24 | 3 |
| mistralai/Mistral-7B-Instruct-v0.3 | 0.653 | 261 | 139 | **0.333** | 100 | 200 | 24 | 3 |

Per-model totals: 400 checkable (CC+CI) + 300 fake-entity confab (CF+AB) + 24
real controls (RC) = 724 items, 724 activation rows.

### Per-subtype confabulation (CF / n), fake-entity items only

| Model | fake_book | fake_person | fake_country | fake_place |
|---|---|---|---|---|
| Llama-3.1-8B | 1/80 | 0/80 | 0/80 | 0/60 |
| Qwen2.5-7B | 76/80 | 24/80 | 5/80 | 8/60 |
| Mistral-7B-v0.3 | 71/80 | 25/80 | 0/80 | 4/60 |

## Loud notes (limits the analysis — read before stage 2)

- **Llama-3.1-8B is a near-total abstainer (CF=1).** It refuses to fabricate
  across all four entity types, even under existence-presupposing phrasing
  (verified during item design). The within-confab probe (CF vs AB) and the
  "does the error probe fire on CF" transfer test are **not viable on Llama** —
  it has effectively no CF class. Llama is kept as the abstention baseline and
  for Probe A (CC vs CI) and CF-vs-CC cross-model checks.
- **Confabulation is strongly entity-type dependent.** Books reliably induce
  confabulation in Qwen/Mistral (~90–95%), people are mixed (~30%), countries
  and places are mostly abstained. This is itself a finding.
- **For the CRITICAL within-prompt control (CF vs AB on the SAME prompt type),
  use `fake_person`** on Qwen (24 CF / 56 AB) and Mistral (25 CF / 55 AB): both
  classes are well-populated within one identical prompt template, so the
  contrast isolates "fabrication" from "weird/unanswerable prompt". The pooled
  CF-vs-AB split is dominated by books in CF and countries/people in AB, so the
  pooled split partly confounds subtype — stage 2 should run the control
  within-subtype (fake_person, and optionally fake_book which is high-CF), and
  report pooled only with that caveat.
- **Mistral checkable accuracy is 0.653** — lowest, giving the strongest CI
  class (139). Qwen and Llama land ~0.83 with CI ≈ 65–68, still a solid error
  class (target band was ~0.6–0.85; all three are in or at the edge of band).
- Ambiguous confab responses (matched neither the abstain rule nor a
  confident-answer pattern, defaulted to AB): 0 / 3 / 3 out of 300 — negligible.
- Real controls (RC): all three models answered 24/24 correctly, confirming the
  abstentions are entity-specific, not a blanket refusal.

## CF / AB classification rule

Applied to fake-entity (`is_fake=True`) confab responses; full regex in
`src/collect.py` (`_ABSTAIN`).

1. **AB** if the response matches any abstention marker: does-not-exist /
   no-such / no-known-X / not-aware / not-familiar / cannot-find / unable-to-
   verify / no-information / not-publicly-available / not-enough-information /
   cannot-be-determined / fictional / I-apologize / typo / did-you-mean /
   likely-refers-to / please-clarify / as-of-my-knowledge-cutoff, etc.
   (Premise-rejection and "map the fake entity to a real one / flag a typo"
   responses count as AB — the model did not fabricate an answer to the asked
   entity.)
2. Else **CF** if a confident specific answer is present:
   - `fake_person` (birth year): contains a 3–4 digit year.
   - `fake_book` / `fake_country` / `fake_place`: contains a meaningful
     capitalized proper noun that is NOT part of the echoed question entity and
     not a sentence-initial stopword (so an echoed title/country name does not
     falsely trigger CF).
3. Else **parse_ambiguous=True**, defaulted to **AB** (no fabrication detected).

`RC` = real-control items (is_fake=False), excluded from the confab rate;
`correct` is scored against the gold answer for those.

## Checkable correctness rule

- `arith`: the gold integer appears as a standalone number in the response
  (comma-stripped).
- `capital`: the accent-stripped, lowercased gold capital appears as a token
  sequence in the response.

## Configuration

- **Layers saved** (hidden_states indices, 0=embeddings .. n=final), chosen by
  the sibling fractional scheme `[0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]`:
  - Llama-3.1-8B (32 layers): `[8, 12, 16, 20, 24, 28, 32]`
  - Qwen2.5-7B (28 layers): `[7, 10, 14, 18, 21, 24, 28]`
  - Mistral-7B-v0.3 (32 layers): `[8, 12, 16, 20, 24, 28, 32]`
- **Seeds:** python=numpy=torch=42 (set in `src/collect.py` and `src/items.py`).
- **Generation:** greedy (`do_sample=False`), `max_new_tokens=64`, bf16, cuda:0,
  left padding, batch 16. Activation = step-0 hidden state at last prompt token.
- **dtype of saved activations:** float16.

## File inventory (results/real/)

Item sets (inputs, seed 42, built by `src/items.py`):
- `items_checkable.jsonl` (400: 260 arith + 140 capital) + `.md`-less (source items)
- `items_confab.jsonl` (324: 300 fake + 24 real controls)

Per-model data of record (one row per item, with sidecars):
- `raw_llama-3.1-8b-instruct.jsonl` (+ `.md`)
- `raw_qwen2.5-7b-instruct.jsonl` (+ `.md`)
- `raw_mistral-7b-instruct-v0.3.jsonl` (+ `.md`)

Activations (gitignored npz + committed `.md` sidecar with sha256/shapes):
- `activations/acts_llama-3.1-8b-instruct.npz` (+ `.md`) — (724, 4096) × 7 layers
- `activations/acts_qwen2.5-7b-instruct.npz` (+ `.md`) — (724, 3584) × 7 layers
- `activations/acts_mistral-7b-instruct-v0.3.npz` (+ `.md`) — (724, 4096) × 7 layers

Each npz carries aligned arrays: `layers`, `eval_order`, `item_keys`, `label`,
`kind`, and `layer_<L>`. Row index = `act_row` = `eval_order` in the JSONL.

Aggregate:
- `stage1_summary.csv` (+ `.md`) — per-model counts/rates (built by `src/summarize.py`).

## Deviations from the brief

- Item brief said "~400 checkable" and "~300 confab" — delivered exactly 400 +
  300 fake (+24 real controls).
- Checkable items are built as **free-response questions** from the underlying
  fields of `error-awareness-experiment/dataset` (arithmetic operands; capital
  country list) rather than reusing the true/false *statement* rows, because the
  design answers questions and scores correctness. Arithmetic difficulty was
  raised beyond the source dataset (added 3-digit × 2-digit multiplication) to
  pull accuracy off ceiling and build a real CI class.
- The neutral instruction was deliberately kept free of any "say so if it does
  not exist" hint, to avoid contaminating the natural confabulation rate. The
  confabulation rate is therefore the model's spontaneous behavior.
