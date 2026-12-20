# Week 13: test cases and expected results

Run everything offline (no API key, no tokens): `python week13.py test`. Expected output is ten `ok` lines then `all ok`, plus `dataset invariants ok (N rows)` once `week13.py build` has produced `dataset/questgen_v0.jsonl`.

| Module | Case | Expected |
|---|---|---|
| `generate.py` | `validate_item` rejects 3 options, duplicate options (case-insensitive), key outside A-D; `parse` returns None on non-JSON | pass |
| `evaluate.py` | ROUGE-L of identical stems = 1, of "a b c d" vs "a x c y" = 0.5; option shuffle is a reproducible permutation that unshuffles to the key | pass |
| `qg.py` | `items_from` drops invalid and non-dict items and keeps CoT extras; `strip_letters` removes "A. " prefixes only when all four options have one; `perm` is a reproducible permutation; the sample has 10 passages | pass |
| `week6.py` | CoT prompt asks for key_concept and learning_objective before the question; extras survive item parsing | pass |
| `week7.py` | 4 Bloom levels each defined; kappa = 1 for identical labels, ~0 for disagreement; prompt embeds the requested level | pass |
| `week8.py` | distractor validity (distinct, not equal to / containing the key); numeric and length format cues; rebuilt item keeps the key and has 4 distinct options | pass |
| `week9.py` | leakage fires when the key is in the stem and not otherwise; collision fires on near-duplicate options; length cue fires on a 1.5x-longer key; reversed rendering maps the key letter to D; composite is None if any criterion is missing | pass |
| `week10.py` | ranks with ties, Spearman +1/-1, Cohen's kappa 1 and ~0, schema consistency rules | pass |
| `week11.py` | coverage, redundancy (None for one item), overlap, and prompt format | pass |
| `week12.py` | each failure mode fires on its own condition only: unanswerable vs factually wrong are disjoint for conditioned items; source-absent and disputed apply to unconditioned items; n/a modes stay False | pass |
| `week13.py` | rejection reasons per condition; dataset invariants: unique ids, 4 options, key in A-D, no RACE gold rows, `status == accepted` iff no reject reasons | pass |

## Expected results of the pipeline (what to check after a full run)
- `runs/items_week6.jsonl` 120 items, `items_week11.jsonl` about 114 (a few of 120 fail the 4-distinct-options rule), `items_week7.jsonl` up to 144 (6 passages x 3 models x 4 levels x 2).
- Week 9 structural rows: round-trip 90-100%, leakage 0%, collision <= 2% on the zero-shot pool; Week 9 judge: 1,002 of 1,002 ratings usable; Week 13 build: 486 items, 466 accepted, 20 rejected.
- `week9.py judge`: usable ratings close to items x judges x 2 orders; a large gap means judge replies failed to parse.
- After `week9.py attach`, `week10/key.csv` has `judge_composite` and `judge_answerability` filled for all 40 rows.
- `dataset/datasheet.md` states how many Week 10 items have human ratings (0 until the rater finishes) and sets `human_validated` accordingly.
- A rerun after a rate-limit stop must print no new `[name] ...` call lines for stages that already finished (cache check).
