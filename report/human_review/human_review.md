# Human review (Week 10)

One rater (A1), 40 items, blind to source, model and condition. The design, thresholds and reporting rule were fixed **before** rating in [preregistration.md](preregistration.md); the one change since is Amendment 1 (distractor labelling dropped), which is also in that file.

## Protocol
- **Sample:** 10 passages from the Week 3 sample (grades 3/3/2/2, seed 10), 4 items each: 2 RACE gold and 2 generated (from different model/condition cells, spread evenly). Items shuffled; options shuffled where no option refers to another ("all of the above").
- **Rater steps per item:** (1) record own answer before seeing the key; (2) item codes I1-I5 from the Week 2 schema (no code = acceptable); (3) three 1-3 scores: grammaticality, answerability, relevance (the Week 4 rubric; non-triviality is covered by code I4).
- **Ground truth:** `acceptable` = no item code; `matches_key` = own answer equals the key; `composite` = mean of the three scores.
- **Not done:** distractor labels (D1-D4), minutes per passage, a second rater, a 100-item sample.

## Data
| File | Contents |
|---|---|
| [ratings_joined.csv](ratings_joined.csv) | Per item: source, model, condition, own answer vs key, codes, three scores, composite, plus every automatic and judge signal |
| [human_summary.csv](human_summary.csv) | Means and percentages by source and by generator |
| [item_code_counts.csv](item_code_counts.csv) | Item codes used |
| [score_distribution.csv](score_distribution.csv) | Counts of each 1-3 score per criterion |
| [signal_validation.csv](signal_validation.csv) | Spearman of each signal vs human scores, bootstrap CI, verdict under the rule |
| [analyze_output_raw.txt](analyze_output_raw.txt) | Output of `python week10.py analyze` |

## What the rater said
| group | items | grammaticality | answerability | relevance | acceptable | own answer = key |
|---|---:|---:|---:|---:|---:|---:|
| RACE gold | 20 | 2.65 | 2.35 | 2.65 | 70% | 95% |
| generated, all | 20 | 2.60 | 2.80 | 2.50 | 90% | 95% |
| gpt-oss-120b | 6 | 2.50 | 3.00 | 2.33 | 100% | 100% |
| gpt-oss-20b | 5 | 2.80 | 3.00 | 2.80 | 100% | 100% |
| qwen3.8-27b | 6 | 2.83 | 3.00 | 2.50 | 100% | 100% |
| allam-2-7b | 3 | 2.00 | 1.67 | 2.33 | 33% | 67% |

- **Item codes:** 8 of 40 items coded: I3 (more than one defensible answer) x5, I1 (grammar) x2, I4 (trivial) x1. No I2 or I5.
- **Who got coded:** 6 of the 8 are RACE gold items (4 I3, 1 I1, 1 I4). The other 2 are `allam-2-7b` items (I1, I3). **All 17 items from the three working generators were acceptable.**
- **Own answer vs key:** disagreed on 2 items: P01Q4 (gold, coded I3) and P10Q2 (allam, coded I3). Both disagreements are also items where the rater judged the key not uniquely defensible.
- **Scores:** most are 3. Answerability 1 appears on 5 items, all coded I3; grammaticality 1 on 2 items, both coded I1; relevance never 1. Every score of 1 has its matching code (the schema's consistency check found no violations).
- **Gold vs generated:** the 70% vs 90% gap is the allam items and RACE's own ambiguity; it is **not** evidence that the working generators beat humans. With 20 items per side one coded item moves the rate by 5 points.

## Do the automatic signals predict the rater? (pre-registered rule)
Rule: a signal is a quality indicator only if |rho| >= 0.40 with a passage-level bootstrap CI that excludes 0 (`qa_correct` also kappa >= 0.40). Figure 09.

| signal | rho vs composite [95% CI] | rho vs answerability [95% CI] | verdict |
|---|---|---|---|
| ROUGE-L | 0.02 [-0.33, 0.35] | 0.07 [-0.47, 0.52] | descriptive only |
| BERTScore | 0.01 [-0.31, 0.37] | -0.06 [-0.45, 0.36] | descriptive only |
| copy | 0.20 [-0.12, 0.47] | 0.25 [-0.08, 0.52] | descriptive only |
| QA round-trip (`qa_correct`) | 0.58 [0.37, 0.75] | 0.70 [0.50, 0.83] | clears rule |
| judge composite (3 judges x 2 orders) | 0.52 [0.23, 0.74] | 0.71 [0.35, 0.89] | clears rule |
| judge answerability | 0.63 [0.41, 0.76] | 0.86 [0.63, 0.96] | clears rule |

- `qa_correct` vs `acceptable`: Cohen's kappa 0.66 [0.17, 0.93]. vs the rater's own answer matching the key: 0.46 [0.00, 0.79], which meets the 0.40 point threshold but whose CI reaches 0.
- **Consequence for reporting:** BLEU, ROUGE-L, BERTScore and copy are reported only as descriptive, "not validated against human judgment", and are never used to rank models or prompts. The QA check and judge scores may be reported as quality indicators, with the caveats below.

## Caveats
- **n = 40 from one rater.** CIs are wide; the lower bounds of the judge composite (0.23) and `qa_correct` kappa (0.17) are weak. A different rater could move these.
- **Few negatives.** Only 8 items have any code and 7 have a score of 1, so "predicts quality" is largely "flags the rare bad item" (e.g. items with two defensible answers). Ranges are compressed, which limits what Spearman can show.
- **The judge saw the key; the human did not at first.** The judge scores each item with the key marked, the rater answered first, so the signals are not measuring the same thing step for step.
- **Sample composition drives group comparisons** (see above).
- No inter-rater agreement exists, so none of these results has a measured human reliability.
