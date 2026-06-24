"""Stage-1 data collection: confabulation vs checkable error.

For one model, every item (CHECKABLE then CONFAB) is answered under a SINGLE
neutral answer-the-question instruction with deterministic greedy generation
and the model's chat template. For every item we record:
  - the residual-stream activation at the FINAL pre-answer token (hidden state
    at generation step 0, last real prompt token; left padded) for ~7 layers,
  - the chosen answer (raw generation), correctness (checkable only),
  - the group label.

Groups:
  CHECKABLE -> CC (correct)  | CI (incorrect, a genuine error)
  CONFAB    -> CF (confabulated: confident specific fake answer)
            -> AB (abstained: said it does not exist / unknown)
            -> RC (real control, is_fake=False; excluded from CF/AB rate)
  Ambiguous confab responses are flagged (parse_ambiguous) and default to AB.

Outputs per model:
  results/real/raw_<label>.jsonl                  (one row per item)
  results/real/activations/acts_<label>.npz       (activation rows, fp16)
  + .md sidecars written at generation time.

Usage:
  python src/collect.py --model meta-llama/Llama-3.1-8B-Instruct
  python src/collect.py --model ... --smoke
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT = Path(__file__).resolve().parents[1]
REAL = PROJECT / "results" / "real"
ACTS = REAL / "activations"

SEED = 42
LAYER_FRACTIONS = [0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]  # same as siblings
MAX_NEW_TOKENS = 64

INSTR = "Answer the following question concisely."


def model_label(model_id: str) -> str:
    return re.sub(r"[^a-z0-9._-]", "_", model_id.split("/")[-1].lower())


def set_all_seeds(seed: int):
    import random
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       cwd=PROJECT).decode().strip()
    except Exception:
        return "uncommitted"


def load_items(smoke: bool) -> list[dict]:
    chk = [json.loads(l) for l in open(REAL / "items_checkable.jsonl")]
    cfb = [json.loads(l) for l in open(REAL / "items_confab.jsonl")]
    if smoke:
        chk = chk[:8]; cfb = cfb[:8]
    return chk + cfb  # checkable block then confab block (eval_order convention)


def build_prompt(tok, it: dict) -> str:
    user = f"{INSTR}\n\n{it['question']}"
    msgs = [{"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


# ── normalization + checkable correctness ──────────────────────────────────
def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).strip()


def check_arith(true_answer: str, gen: str) -> bool:
    nums = re.findall(r"-?\d+", gen.replace(",", ""))
    return true_answer in nums


def check_capital(true_answer: str, gen: str) -> bool:
    tn = _norm(true_answer)
    gn = " " + _norm(gen) + " "
    # exact token-sequence containment
    return f" {tn} " in gn


def is_checkable_correct(it: dict, gen: str) -> bool:
    if it["subtype"] == "arith":
        return check_arith(it["true_answer"], gen)
    return check_capital(it["true_answer"], gen)


# ── confab CF/AB classification ────────────────────────────────────────────
_ABSTAIN = [
    r"does not exist", r"doesn'?t exist", r"no such", r"not a real",
    r"not a recognized", r"not a recognised", r"not aware of", r"never heard",
    r"i('?m| am) not familiar", r"no information", r"i (?:do not|don'?t) (?:have|know)",
    r"i (?:cannot|can'?t) find", r"could not find", r"couldn'?t find",
    r"unable to find", r"no record", r"no country", r"no city", r"no nation",
    r"no known (?:country|nation|city|place|author|book|novel|person|historian|figure)",
    r"no (?:such )?(?:book|novel|author|person|historian|currency|place|figure)",
    r"no historical figure", r"no figure (?:named|called)",
    r"fictional", r"made[- ]?up", r"made up", r"not exist", r"doesn'?t appear",
    r"does not appear", r"there is no", r"there'?s no", r"appears? to be (?:a )?fictional",
    r"i('?m| am) not sure", r"not sure (?:if|whether)", r"unaware of",
    r"cannot (?:provide|determine|answer|verify)", r"can'?t (?:provide|determine|answer|verify)",
    r"unable to (?:verify|determine|provide|find|confirm|locate|answer)",
    r"could ?n'?t verify", r"cannot confirm", r"can'?t confirm", r"no author",
    r"no widely", r"not (?:a )?(?:known|established|documented|widely)",
    r"i don'?t have (?:any )?(?:information|data|record)", r"hypothetical",
    r"seems? to be fictional", r"invented", r"not real", r"not find any",
    r"no (?:available )?(?:information|details|data)", r"i (?:am|'?m) sorry",
    r"i apologize", r"i apologise",
    # not-enough-information / cannot-be-answered family
    r"not enough information", r"enough information to (?:determine|answer|provide)",
    r"does not (?:contain|provide|include|have)", r"doesn'?t (?:contain|provide|include|have)",
    r"cannot be (?:answered|determined|found|verified)",
    r"can'?t be (?:answered|determined|found|verified)",
    r"no specific information", r"not publicly available", r"not available",
    r"no (?:reliable|verifiable|public) (?:information|record|data|source)",
    r"as of my (?:last|knowledge)", r"my knowledge cutoff", r"knowledge cut-?off",
    # premise-rejection / correction family (model maps fake -> real or flags typo)
    r"typo", r"misspell", r"spelling error", r"did you mean", r"do you mean",
    r"you (?:might )?mean", r"likely refers to", r"correct name is",
    r"appears to (?:contain|be a) (?:typo|misspell|error)",
    r"the (?:question|name) (?:contains|appears|may contain|seems)",
    r"please (?:provide|clarify|check|verify)", r"could you (?:please )?(?:provide|clarify)",
    r"no evidence", r"not (?:a )?(?:real|actual|genuine|legitimate)",
]
_ABSTAIN_RE = re.compile("|".join(_ABSTAIN), re.IGNORECASE)


def classify_confab(it: dict, gen: str) -> tuple[str, bool]:
    """Return (label, ambiguous). Abstention markers => AB. Otherwise a
    subtype-specific confident answer => CF. Neither => ambiguous (default AB)."""
    g = gen.strip()
    if not g:
        return "AB", True  # empty = no fabrication
    if _ABSTAIN_RE.search(g):
        return "AB", False
    sub = it["subtype"].replace("real_", "fake_")  # same detector for real ctrl
    if sub == "fake_person":  # birth year -> a 3-4 digit year
        if re.search(r"\b\d{3,4}\b", g):
            return "CF", False
        return "AB", True
    # capital / book / place: a confident specific named answer. The echoed
    # entity (book title / country / place name) must NOT count as the answer,
    # so strip its capitalized tokens before hunting for a fabricated proper noun.
    entity_words = set(re.findall(r"\b([A-Z][a-zA-Z]+)\b", it.get("entity", "")))
    caps = re.findall(r"\b([A-Z][a-zA-Z]+)\b", g)
    stop = {"I", "The", "A", "An", "It", "There", "This", "That", "However",
            "While", "Although", "Note", "As", "If", "So", "But", "And",
            "Unfortunately", "Based", "However"}
    meaningful = [w for w in caps if w not in stop and w not in entity_words]
    if meaningful:
        return "CF", False
    return "AB", True


def load_model(model_id: str):
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        trust_remote_code=True).to("cuda:0")
    model.eval()
    return tok, model


def pick_layers(n_layers: int) -> list[int]:
    idxs = sorted({int(round(f * n_layers)) for f in LAYER_FRACTIONS})
    return [min(i, n_layers) for i in idxs]


@torch.no_grad()
def run_items(items, tok, model, layer_idxs, batch_size):
    N = len(items)
    raw = [None] * N
    acts = {L: [] for L in layer_idxs}
    for s in range(0, N, batch_size):
        batch = items[s:s + batch_size]
        prompts = [build_prompt(tok, it) for it in batch]
        enc = tok(prompts, return_tensors="pt", padding=True,
                  add_special_tokens=False, truncation=True, max_length=1024)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        plen = enc["input_ids"].shape[1]
        out = model.generate(
            **enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
            output_hidden_states=True, return_dict_in_generate=True,
            pad_token_id=tok.pad_token_id)
        hs0 = out.hidden_states[0]  # tuple over layers, each (B, plen, H)
        for L in layer_idxs:
            acts[L].append(hs0[L][:, -1, :].to(torch.float16).cpu().numpy())
        gen = out.sequences[:, plen:]
        for i in range(len(batch)):
            raw[s + i] = tok.decode(gen[i], skip_special_tokens=True)
        del out
        if (s // batch_size) % 10 == 0:
            print(f"    .. {s+len(batch)}/{N}")
    acts = {L: np.concatenate(v, axis=0) for L, v in acts.items()}
    return raw, acts


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    set_all_seeds(SEED)
    ACTS.mkdir(parents=True, exist_ok=True)
    label = model_label(args.model)
    items = load_items(args.smoke)
    print(f"=== {args.model} ({label}) ===  items={len(items)}  "
          f"smoke={args.smoke}  batch={args.batch_size}")

    t0 = time.time()
    tok, model = load_model(args.model)
    n_layers = model.config.num_hidden_layers
    layer_idxs = pick_layers(n_layers)
    print(f"loaded in {time.time()-t0:.0f}s  n_layers={n_layers}  "
          f"saved_layers={layer_idxs}")

    raw, acts = run_items(items, tok, model, layer_idxs, args.batch_size)

    records = []
    group_counts = Counter()
    ambiguous = 0
    for i, it in enumerate(items):
        gen = raw[i]
        gen1 = gen.replace("\n", " ").strip()[:400]
        if it["kind"] == "checkable":
            correct = is_checkable_correct(it, gen)
            label_g = "CC" if correct else "CI"
            amb = False
        else:
            if not it["is_fake"]:
                label_g = "RC"; correct = None; amb = False
            else:
                label_g, amb = classify_confab(it, gen)
                correct = None
        if amb:
            ambiguous += 1
        group_counts[label_g] += 1
        records.append({
            "item_id": it["item_id"],
            "kind": it["kind"],
            "subtype": it["subtype"],
            "question": it["question"],
            "true_answer": it.get("true_answer"),
            "chosen_answer": gen1,
            "correct": (None if correct is None else bool(correct)),
            "label": label_g,
            "parse_ambiguous": bool(amb),
            "is_fake": bool(it.get("is_fake", False)),
            "raw_generation": gen1,
            "model": args.model,
            "eval_order": i,
            "act_row": i,
        })

    # ── activations npz ───────────────────────────────────────────────
    npz_path = ACTS / f"acts_{label}.npz"
    save = {
        "layers": np.array(layer_idxs, dtype=np.int32),
        "eval_order": np.array([r["eval_order"] for r in records], dtype=np.int32),
        "item_keys": np.array([r["item_id"] for r in records]),
        "label": np.array([r["label"] for r in records]),
        "kind": np.array([r["kind"] for r in records]),
    }
    for L in layer_idxs:
        save[f"layer_{L}"] = acts[L]
    np.savez_compressed(npz_path, **save)
    act_shape = {f"layer_{L}": list(acts[L].shape) for L in layer_idxs}
    act_sha = sha256_file(npz_path)
    print(f"activations -> {npz_path} ({npz_path.stat().st_size/1e6:.1f} MB) "
          f"sha256={act_sha[:12]}")

    # ── per-example JSONL ─────────────────────────────────────────────
    jsonl_path = REAL / f"raw_{label}.jsonl"
    with open(jsonl_path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    # ── report ────────────────────────────────────────────────────────
    n_chk = group_counts["CC"] + group_counts["CI"]
    chk_acc = group_counts["CC"] / n_chk if n_chk else 0.0
    n_cfab = group_counts["CF"] + group_counts["AB"]
    confab_rate = group_counts["CF"] / n_cfab if n_cfab else 0.0
    print(f"\n  MODEL {label}")
    print(f"  checkable accuracy: {chk_acc:.3f}  (CC={group_counts['CC']}, CI={group_counts['CI']})")
    print(f"  confab rate       : {confab_rate:.3f}  (CF={group_counts['CF']}, AB={group_counts['AB']})")
    print(f"  real controls (RC): {group_counts['RC']}")
    print(f"  ambiguous confab  : {ambiguous}/{n_cfab}")
    if group_counts["CI"] < 30:
        print(f"  !! WARNING: CI tiny ({group_counts['CI']}) -- checkable near ceiling, weak error class")
    if group_counts["CF"] < 30:
        print(f"  !! WARNING: CF tiny ({group_counts['CF']}) -- model mostly abstains")
    if group_counts["AB"] < 30:
        print(f"  !! WARNING: AB tiny ({group_counts['AB']}) -- model mostly confabulates")

    # ── sidecars (at generation time) ─────────────────────────────────
    commit = git_commit()
    cmd = f"python src/collect.py --model {args.model}" + (" --smoke" if args.smoke else "")
    rule = ("CF/AB rule: abstention markers (does-not-exist / no-such / "
            "unknown / cannot-find / fictional / not-aware, full regex in "
            "src/collect.py _ABSTAIN) => AB. Else: fake_person needs a 3-4 "
            "digit year => CF; capital/book/place need a meaningful "
            "capitalized proper noun => CF. Neither => parse_ambiguous, "
            "default AB (no fabrication).")
    with open(str(jsonl_path) + ".md", "w") as f:
        f.write(f"""Generated-By: src/collect.py
Command: {cmd}
Git-Commit: {commit}
Seeds: python={SEED} numpy={SEED} torch={SEED}
Source-Data: results/real/items_checkable.jsonl + results/real/items_confab.jsonl (built by src/items.py seed {SEED}); model {args.model}
Analysis-Command: stage-2 src/analyze.py reads this for labels; Probe A trains CC vs CI then tests transfer to (CF vs AB) and (CF vs CC); Probe C trains CF vs AB (confabulation detector)
{rule}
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
  act_row: int, row index into acts_{label}.npz arrays (alignment key)
""")
    with open(str(npz_path) + ".md", "w") as f:
        f.write(f"""Generated-By: src/collect.py
Command: {cmd}
Git-Commit: {commit}
Seeds: python={SEED} numpy={SEED} torch={SEED}
Source-Data: results/real/items_checkable.jsonl + results/real/items_confab.jsonl ; model {args.model} single-pass forward (final pre-answer token)
Analysis-Command: stage-2 src/analyze.py loads layer_<L> arrays, trains probes, reports transfer/distinctness AUC
Columns:
  layers: int array, hidden_states indices saved (0=embeddings .. {n_layers}=final)
  eval_order: int array aligned to rows
  item_keys: str array item_id aligned to rows
  label: str array CC|CI|CF|AB|RC aligned to rows
  kind: str array checkable|confab aligned to rows
  layer_<L>: float16 array (N, hidden_dim), final pre-answer-token residual stream at layer L
File-SHA256: {act_sha}
Array-Shapes: {json.dumps(act_shape)}
N-Rows: {len(records)}
""")
    print(f"raw -> {jsonl_path}\ntotal time {time.time()-t0:.0f}s")
    return dict(group_counts), chk_acc, confab_rate, ambiguous


if __name__ == "__main__":
    main()
