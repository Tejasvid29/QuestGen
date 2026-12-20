# Results, week by week

CSV tables are in this folder; figures are in [../figures/](../figures/). Week 5's full write-up is [week5_baseline_results.md](week5_baseline_results.md). Human and LLM reviews have their own folders.

**Reading rule.** Cells hold tens of items. Differences of a few points are noise. Nothing here ranks models or prompts unless a signal cleared the human-validation rule (see [../human_review/](../human_review/)).

## Weeks 3 and 5: baseline (20 passages, 4 models, zero-shot vs 2-shot)
Tables: [week3_valid_items.csv](week3_valid_items.csv), [week5_baseline.csv](week5_baseline.csv). Figures 01, 02.

| model | valid items, zero-shot | few-shot | QA agrees with key, zero-shot | few-shot |
|---|---:|---:|---:|---:|
| allam-2-7b | 8 | 66 | 38% (3/8) | 47% |
| gpt-oss-120b | 79 | 80 | 97% | 98% |
| gpt-oss-20b | 79 | 72 | 96% | 93% |
| qwen3.8-27b | 80 | 80 | 98% | 99% |
| RACE gold (leave-one-out) | | | 82% | |

- ROUGE-L is 0.23-0.28 and BERTScore F1 0.29-0.34 in every row including gold, so the similarity metrics cannot rank anything. BLEU-4 is the least informative column.
- Few-shot repaired allam's format but not its correctness. For the other models, the conditions are indistinguishable.
- Stems copy about 40% of their words from one passage sentence, close to gold (0.38).

## Week 6: chain-of-thought (10 passages x 3 models)
Tables: [week6_cot_vs_zeroshot.csv](week6_cot_vs_zeroshot.csv), [week6_paired_difference.csv](week6_paired_difference.csv). Figures 03, 04.

| model | condition | valid | QA agrees | copy | ROUGE-L |
|---|---|---:|---:|---:|---:|
| gpt-oss-120b | zero-shot / CoT | 39 / 40 | 100% / 100% | 0.36 / 0.36 | 0.26 / 0.22 |
| gpt-oss-20b | zero-shot / CoT | 40 / 40 | 95% / 100% | 0.38 / 0.41 | 0.23 / 0.22 |
| qwen3.8-27b | zero-shot / CoT | 40 / 40 | 100% / 92% | 0.42 / 0.39 | 0.26 / 0.23 |

Paired CoT minus zero-shot (pooled, 95% CI over passages): QA agreement -0.008 [-0.075, +0.034]; copy +0.002 [-0.028, +0.031]; ROUGE-L -0.025 [-0.053, +0.002]. CoT used 13% more tokens. **No measurable effect**; the QA check is at ceiling, so it could not have shown a gain.

## Week 7: Bloom-level control (6 passages x 3 models x 4 levels, 133 items)
Table: [week7_confusion.csv](week7_confusion.csv); raw report [week7_report_raw.txt](week7_report_raw.txt). Figure 05.

| requested | remember | understand | apply | analyze | recall |
|---|---:|---:|---:|---:|---:|
| remember | 33 | 1 | 0 | 0 | 97% |
| understand | 9 | 22 | 0 | 2 | 67% |
| apply | 0 | 0 | 32 | 0 | 100% |
| analyze | 1 | 3 | 0 | 30 | 88% |

Level-control accuracy 88% exact, 95% within one level (chance 25%) by the primary classifier; by generator 92% (120b), 81% (20b), 92% (qwen). Classifier agreement kappa 0.72 (80% exact, 88 items). With no level requested, zero-shot items are 71% remember / 25% understand / 0% apply / 4% analyze, RACE gold 29 / 43 / 5 / 24. No human Bloom labels.

## Week 8: distractor strategies (6 passages x 2 questions, 144 sets)
Tables: [week8_distractors_by_strategy.csv](week8_distractors_by_strategy.csv), [week8_distractors_by_model.csv](week8_distractors_by_model.csv). Figure 06.

| strategy | sets | collision | closed-book accuracy | format cue | plausibility (1-3) |
|---|---:|---:|---:|---:|---:|
| plain | 36 | 6% | 58% | 3% | 1.66 |
| near-miss | 36 | 8% | 53% | 3% | 1.72 |
| misconception | 36 | 8% | 72% | 17% | 1.65 |
| wrong-unit | 36 | 3% | 56% | 6% | 1.61 |
| RACE gold | 12 | 8% | 58% | 0% | 1.69 |

Strategies are close to each other and to RACE's own distractors. Misconception distractors make items easier to guess and show the most format cues. All 144 generated sets were valid. No human review of distractors exists (dropped, Amendment 1).

## Week 9: structural checks and judge
Structural: [../llm_review/structural_checks.csv](../llm_review/structural_checks.csv), figure 07. Judge and bias probes: see [../llm_review/](../llm_review/), figure 08.

## Week 11: conditioned vs no-passage (10 topics x 3 models)
Tables: [week11_conditioned_vs_unconditioned.csv](week11_conditioned_vs_unconditioned.csv), [week11_bloom_distribution.csv](week11_bloom_distribution.csv). Figure 12. Design: [../../week11_design.md](../../week11_design.md).

| | passage-conditioned | no passage |
|---|---:|---:|
| items | 119 | 114 |
| supported by the passage | 92-100% | 13-19% |
| source-absent | 0% | 81-87% |
| redundancy (pairwise Jaccard of stems) | 0.04-0.05 | 0.09-0.10 |
| closed-book accuracy | 72-85% | 89-92% |
| overlap with the conditioned set | | about 0.11 |
| Bloom remember / understand / apply / analyze | 69 / 25 / 0 / 6 | 21 / 23 / 48 / 8 |

Descriptive, not a horse race. The "apply" jump partly reflects the classifier's definition (use information outside the passage). Sentence coverage (40-44% for no-passage items) is inflated by shared topic words; "supported by the passage" is the better grounding number. The "disputed" hallucination flag is unstable (7 of 114 here, 0 in Week 12).

## Week 12: failure modes (353 items)
Tables: [week12_failure_modes.csv](week12_failure_modes.csv), [week12_failure_modes_pooled.csv](week12_failure_modes_pooled.csv); raw [week12_report_raw.txt](week12_report_raw.txt). Figure 13.

| condition | items | unanswerable | factually wrong | leakage | trivially guessable | off-objective | source-absent | clean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| zero-shot | 119 | 2 | 1 | 0 | 55 | 2 | n/a | 61 |
| CoT | 120 | 7 | 2 | 0 | 52 | 5 | n/a | 62 |
| no passage | 114 | n/a | 0 | 1 | 37 | 8 | 98 | 10 |

Conditioned items rarely fail structurally; about 45% are answerable without the passage by both small models (RACE gold: 73% in Week 9, so this flags exam-style items in general). No-passage items fail mainly by being off-source. CoT has slightly more unanswerable items (7 vs 2: 4 qwen, 3 gpt-oss-20b).

## Week 13: dataset
486 items (zero-shot 119, CoT 120, no-passage 114, Bloom 133); 466 accepted, 20 rejected (16 not recoverable from the passage, 4 option collisions, 1 leakage). No passage text or gold items. Datasheet: [../key_details/datasheet.md](../key_details/datasheet.md). Every row has `human_validated = false`; only the 40 Week 10 items have human ratings, and those are in [../human_review/](../human_review/).
