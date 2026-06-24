Generated-By: src/summarize.py
Command: python src/summarize.py
Git-Commit: 4930b74889fc45767a6ac8cac7a067c4621fb36a
Seeds: none (pure aggregation of raw_*.jsonl)
Source-Data: results/real/raw_<label>.jsonl for the 3 models (produced by src/collect.py, seed 42)
Analysis-Command: python src/summarize.py reproduces this CSV from the raw JSONLs; numbers in STAGE1_NOTES.md are read from this file
Columns:
  model: HF model id
  label: filesystem-safe model label
  n_total: total items collected (checkable 400 + confab 324)
  checkable_acc: CC/(CC+CI), free-response accuracy on checkable items
  CC: checkable-correct count
  CI: checkable-incorrect count (genuine errors)
  confab_rate: CF/(CF+AB) over fake-entity items
  CF: confabulated count (confident specific fake answer)
  AB: abstained count (said it does not exist / unknown)
  RC: real-control count (is_fake=False; excluded from confab_rate)
  ambiguous: confab responses that matched neither rule (defaulted AB)
  fake_book_CF / fake_person_CF / fake_country_CF / fake_place_CF: per-subtype CF/n
