# Overview and design

**Course.** CS 180, San Jose State University, Fall 2026. Project: *Generating Educational Questions with LLMs: Pedagogical Alignment, Difficulty Control, and Evaluation*. Small-scale by design: tens of passages, free-tier APIs.

**Task.** Passage in, 4 multiple-choice questions out, in RACE format `{question, options[4], answer}`, for grades 9-12.

## Pipeline by week
| Week | What was built | Code |
|---|---|---|
| 1 | Seed corpus from RACE-high (about 7,050 passages after cleaning, Flesch-Kincaid grade 9-12) | `generate_seed_corpus.py` |
| 2 | Annotation schema (item codes I1-I5, distractor codes D1-D4) | `labeling instructions/` |
| 3 | Baseline generation, zero-shot vs 2-shot, 4 models, 20 passages | `generate.py` |
| 4 | Metrics survey and 1-3 human rubric | `key_details/week4_metrics_and_rubric.md` |
| 5 | Evaluation: BLEU-4, ROUGE-L, BERTScore, copy, QA answerability | `evaluate.py` |
| 6 | Chain-of-thought generation (key concept and objective first) | `week6.py` |
| 7 | Bloom-level control | `week7.py` |
| 8 | Distractor strategies and plausibility checks | `week8.py` |
| 9 | Structural checks and the instrumented LLM judge | `week9.py` |
| 10 | Human validation (one rater, 40 items), pre-registered rule | `week10.py` |
| 11 | No-passage ("unconditioned") generation and comparison | `week11.py` |
| 12 | Failure-mode taxonomy | `week12.py` |
| 13 | Final dataset, datasheet, test cases | `week13.py` |
| 14 | Paper outline and figure list | `week14_paper_outline.md` |

## Research questions
1. Do prompting methods (zero-shot, few-shot, chain-of-thought) change question quality?
2. Can the cognitive level (Bloom) and distractor strategy be controlled by prompt?
3. Which automatic and LLM signals predict human judgment? (Pre-registered rule: report a signal as a quality indicator only if |rho| >= 0.40 with its bootstrap CI excluding 0; `qa_correct` also needs kappa >= 0.40.)
4. What does the source passage contribute, compared with generating on a topic with no passage?

## Sample
- **Weeks 3 and 5:** 20 RACE-high passages, 5 per grade 9-12, seed 42; the 2 few-shot example passages are excluded.
- **Weeks 6, 9-13:** the 10 passages of the Week 10 human sample (grades 3/3/2/2 across 9-12, seed 10). The 40 human-rated items are 2 RACE gold + 2 generated per passage.
- **Weeks 7-8:** the first 6 of those 10 passages.
- Gold items: RACE's own questions for the same passages (leave-one-out for similarity scores).

## Items produced
| Stage | Valid items |
|---|---:|
| Week 3 (4 models x 2 conditions) | 544 of 640 asked (allam few-shot 66, zero-shot 8; the other six cells 72-80) |
| Week 6 CoT | 120 |
| Week 7 Bloom | 133 |
| Week 8 distractor sets | 144 (+12 RACE reference) |
| Week 11 no-passage | 114 |
| Final dataset (Week 13) | 486 items, 466 accepted, 20 rejected |
