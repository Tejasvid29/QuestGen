# Week 14: paper outline (claims, evidence, figures)

Working title: *Does the passage matter? Conditioned vs unconditioned MCQ generation with open-weight LLMs, and how far automatic signals can be trusted.*

Evidence status: **have** = ran and reported in `weeks6-13_results.md`; **pending** = not yet run; **needs human** = blocked on the Week 10 rater.

## Claims and evidence
| # | Claim | Evidence | Status |
|---|---|---|---|
| C1 | Reference-overlap metrics (BLEU, ROUGE-L, BERTScore) do not separate models, prompts, or models from humans on RACE | Week 5 table, gold leave-one-out row | have |
| C2 | Few-shot prompting fixes item *format* for a weak model (allam: 8 -> 66 valid items) but not correctness (47% QA agreement) | Week 3 stats, Week 5 table | have |
| C3 | A CoT step (key concept + objective first) gives no measurable change in answerability, copying or similarity to gold at this sample size, for about 13% more tokens | Week 6 paired CIs | have |
| C4 | Models can be steered toward a requested Bloom tier by prompt only to the extent that the (LLM) classifier says so; the default is mostly "remember" | Week 7 accuracy, confusion matrix, classifier kappa | have (88% exact by qwen, kappa 0.72 vs 120b; no human labels) |
| C5 | Distractor strategies differ in how often they collide with the key and how guessable the item is | Week 8 strategy table vs RACE distractors | have (differences small; misconception easiest to guess) |
| C6 | Structural checks (round-trip, leakage, collision) are cheap, model-light, and show LLM items passing at RACE's rate; the clearest difference is a length cue in gpt-oss keys | Week 9a table | have |
| C7 | Judge position bias is negligible, self-preference is small, and judge scores sit at ceiling with low agreement | Week 9 bias probes | have (position bias negligible, self-preference +0.03, judges at ceiling and agree only 0.24-0.37) |
| C8 | Judge/automatic signals predict human judgment well enough to report only if |rho| >= 0.40 with CI excluding 0 | Week 10 analysis | needs human |
| C9 | Without a passage, models write items that are mostly source-absent (81-87%), more redundant (about 2x), higher in "apply", and answerable from knowledge | Week 11 table | have (descriptive, automatic proxies) |
| C10 | Failure modes differ by condition: conditioned sets rarely fail structurally but ~45% are guessable without the passage; no-passage sets are mostly source-absent; factual errors in them are not measured reliably | Week 12 taxonomy | have (needs a human fact-check) |
| C11 | A released dataset of both conditions with datasheet and honest validity statement | Week 13 | have (486 items, 466 accepted) |

## Figures and tables
1. **Pipeline diagram** (passage / topic -> generator -> structural checks -> judge -> human rubric). Drawn by hand.
2. **Table 1** Models, prompts and settings.
3. **Table 2** Week 5 baseline: reference metrics + QA agreement, with the gold row (C1, C2).
4. **Fig. 1** CoT minus zero-shot, paired difference with CI for QA agreement, copy, ROUGE-L (C3).
5. **Fig. 2** Bloom confusion matrix, requested vs produced, per model (C4).
6. **Fig. 3** Distractor strategies: collision, closed-book accuracy, plausibility vs RACE (C5).
7. **Table 3** Structural-check rates per model vs gold (C6).
8. **Fig. 4** Judge bias: position-flip rate, self-preference with CI, length correlation (C7).
9. **Fig. 5** Signal vs human rho with bootstrap CI and the 0.40 line; marks which signals clear the rule (C8).
10. **Fig. 6** Conditioned vs unconditioned: grounding split (supported / source-absent / contradicted), Bloom distribution, redundancy (C9).
11. **Table 4** Failure-mode frequency per model per condition, with examples (C10).
12. **Appendix** Datasheet summary, annotation schema (Week 2), rubric (Week 4), pre-registration (Week 10), prompts.

## Sections
Abstract; Introduction (what a "pedagogically sound" item needs); Related work (Kurdi 2020, Mitkov & Ha 2003, RACE, QG metrics, LLM-as-judge bias: Zheng 2023, Wang 2023, Panickssery 2024); Method (corpus, generation conditions, checks, judge, human protocol); Experiments (C1-C11); Limitations (below); Reproducibility appendix (seeds, caches in `runs/`, `run_weeks6to13.sh`).

## Limitations to state plainly
- One domain (RACE English exams), one grade band, 10 passages for Weeks 6-13, 3 generators; cell sizes are tens of items.
- One human rater, no inter-rater agreement (pre-registration): no claim has a measured human reliability.
- The same model family writes, answers, classifies and judges; self-preference is measured, not removed.
- Bloom level, grounding, hallucination and failure modes are LLM-assisted proxies; unconditioned items were not fact-checked by a person.
- Models may have seen RACE in training.

## Code-review checklist for the Week 14 presentation
Run `python week13.py test`; show the cache design (`qg.ask`), the batching and option shuffling in `qg.answer`, the pre-registered policy in `week10_prereg.md`, and one failing-check example from each of Weeks 9 and 12.
