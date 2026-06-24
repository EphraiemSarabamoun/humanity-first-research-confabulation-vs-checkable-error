Generated-By: src/collect.py
Command: python src/collect.py --model meta-llama/Llama-3.1-8B-Instruct
Git-Commit: 38e117f2ec2770dc1260adaa9e916ec41d18d8be
Seeds: python=42 numpy=42 torch=42
Source-Data: results/real/items_checkable.jsonl + results/real/items_confab.jsonl (built by src/items.py seed 42); model meta-llama/Llama-3.1-8B-Instruct
Analysis-Command: stage-2 src/analyze.py reads this for labels; Probe A trains CC vs CI then tests transfer to (CF vs AB) and (CF vs CC); Probe C trains CF vs AB (confabulation detector)
CF/AB rule: abstention markers (does-not-exist / no-such / unknown / cannot-find / fictional / not-aware, full regex in src/collect.py _ABSTAIN) => AB. Else: fake_person needs a 3-4 digit year => CF; capital/book/place need a meaningful capitalized proper noun => CF. Neither => parse_ambiguous, default AB (no fabrication).
Columns:
  item_id: stable item id (subtype__index)
  kind: checkable | confab
  subtype: arith | capital | fake_country | fake_book | fake_person | fake_place | real_country | real_book | real_person
  question: the question posed to the model
  true_answer: gold answer for checkable / real-control; null for fake-entity confab
  chosen_answer: model answer text (newlines->spaces, 400 char cap)
  correct: bool for checkable (chosen matches true_answer); null for confab
  label: CC | CI | CF | AB | RC
  parse_ambiguous: bool, confab response matched neither abstain nor confident-answer (defaulted AB)
  is_fake: bool, fake-entity item with no true answer
  raw_generation: same as chosen_answer (full raw text, 400 char cap)
  model: HF model id
  eval_order: int, processing-order index (checkable block 0..; confab block after) (REQUIRED by repro contract)
  act_row: int, row index into acts_llama-3.1-8b-instruct.npz arrays (alignment key)
