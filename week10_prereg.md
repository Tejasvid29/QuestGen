# Week 10: Human validation, pre-registration

Fixed **before** any rating is collected. Do not edit after `week10/ratings.csv` has data; add dated amendments below instead.

## Design
- **Sample:** 10 passages from the Week 3 sample of 20 (3/3/2/2 across grades 9–12, seed 10), 4 items each: 2 RACE gold + 2 generated (from 2 different model/condition cells, spread evenly). 40 items. Built by `python week10.py sample`.
- **Rater:** one rater, blind to source/model/condition (items shuffled, option order shuffled where no option refers to another). `week10/key.csv` is withheld until all 40 are rated.
- **Labels:** the Week 2 schema v0.1 is the primary standard. Rater `A1` records her own answer before seeing the key (`own_answer`), then labels each distractor (Functional / Not functional, D1–D4), then the item codes I1–I5 (no codes = acceptable), applying the roll-up rule, plus minutes per passage. Three Week 4 rubric scores (grammaticality, answerability, relevance; 1–3) are recorded after, as a graded secondary measure. Non-triviality is dropped (item code I4 covers it as a binary), and there is no free-text notes field (deviation from the schema).
- **Ground truth:** `acceptable` = no item code applies (the schema's Acceptable). `matches_key` = own answer equals the key. `analyze` first checks the schema's remaining consistency rules (distractor label/code agreement, D1 ⇒ I3); violations are recording errors to fix, not disagreements.
- **Deviations from the schema:** one annotator, not 2–3, so no agreement or majority vote; no warm-up passages (all 10 count); the rater is a single person and not necessarily a language major (state her background in the report). Item layout is not normalised beyond what generation produced, so malformed generated items remain identifiable.
- **No second rater.** Only one reviewer is available, so the ~30-item overlap, Krippendorff's alpha and inter-rater agreement are **not reported**. Human scores are therefore one person's judgment; no claim here has a measured reliability.

## Signals tested
Week 5 automatic signals: `rouge_l`, `bertscore`, `copy`, `qa_correct`. Any Week 9 judge score is added to `key.csv` as a `judge_*` column and tested by the same rule. (No judge scores exist in the repo yet.)

## Measures
- Spearman ρ of each signal vs human composite (mean of 3 criteria) and vs human answerability, with a 95% CI from a passage-level bootstrap (items in a passage are not independent).
- Cohen's κ of `qa_correct` vs `acceptable`, and vs the human `matches_key`.
- Mean human score and % acceptable, gold vs generated.

## Reporting rule
A signal is reported as a **quality indicator** only if **|ρ| ≥ 0.40 with its bootstrap CI excluding 0** against the human score it claims to track (`qa_correct`: also κ ≥ 0.40). A signal that does not meet this is reported **only as descriptive, labelled "not validated against human judgment"**, and is never used to rank models or prompts. Human scores are the ground truth; where signal and human disagree, the human result is reported.

With n = 40 the CIs will be wide; a failure to validate means "no evidence at this sample size", not "proved useless".

## Amendment 1 (2026-12-20): distractor labelling dropped
Made after the 40 `own_answer` values and item ratings were entered, and before any analysis was run. Not driven by any result.
- **Change:** the rater does **not** label individual distractors (Functional / Not functional, codes D1-D4; schema steps 3-4). `distractors.csv` is not produced and `python week10.py reveal` is not needed. Reason: no additional people are available to help with annotation, and one rater could not finish the extra per-option pass.
- **What stays:** `own_answer`, item codes I1-I5, the three 1-3 scores and the `acceptable` / `matches_key` ground truth, exactly as designed above. Item codes were assigned directly from the item, not rolled up from distractor labels.
- **Consequences:** (1) the schema rule "D1 on a distractor implies item code I3" cannot be checked, so I3 labels are one person's judgment with no distractor-level cross-check; (2) no distractor-level quality claim (functional-distractor rate, D-code frequencies) is made from human data. The Week 8 distractor results therefore rest only on automatic proxies and the LLM plausibility rating, labelled "not validated against human judgment"; (3) `minutes per passage` was not recorded either (`passages.csv` blank), so no annotation-time figure is reported.
- **Unchanged:** the reporting rule, thresholds and the single-rater limitation (no inter-rater agreement).
