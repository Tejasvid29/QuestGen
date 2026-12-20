# Week 11: Open-ended comparison design

**Question.** What does the source passage contribute? Compare MCQs written *with* the passage (conditioned) against MCQs written about the same topic *without* it (unconditioned). Descriptive, not a horse race: for each axis we report what each condition produces that the other misses.

## Setup (`week11.py run`)
- **Topics.** One per passage of the 10-passage Week 10 sample. `gpt-oss-120b` read the passage and named a 2-6 word topic with no passage-specific names ("pedestrian safety", not "the 2009 Chicago report"). The topic is the only thing the question writer sees.
- **Prompt.** "A teacher is preparing a quiz for grade 9-12 students on the topic below. No reading passage is provided. Write exactly 4 multiple-choice questions on what a student should know about this topic." Same JSON format, temperature (0.7), seed and models (gpt-oss-20b, gpt-oss-120b, qwen3.8-27b) as the Week 3 baseline.
- **Conditioned set for comparison.** The Week 3 zero-shot items from the same models and passages (the closest prompt to the unconditioned one: no examples, no reasoning step).

## Axes and measures (`week11.py compare`)
| # | Axis | Measure | Reading |
|---|---|---|---|
| 1 | Topic coverage vs the source | Share of passage sentences (>= 8 words) sharing >= 2 content words with some item's stem + key | Low for unconditioned = it never touches most of the passage; low for conditioned = narrow |
| 2 | Cognitive level | Bloom level per item (Week 7 classifier, blind to condition) | Distribution shift between conditions |
| 3 | Factual grounding | With the passage and a "none" option, does a QA model pick the key (supported), "none" (source-absent), or another option (contradicted) | Share of unconditioned items the passage supports vs never mentions |
| 4 | Hallucination | Unconditioned only: the verifier models (gpt-oss-20b, qwen3.8-27b; never the item's own generator) answer closed-book; "disputed" = every verifier disagrees with the key | A lower bound on invented or ambiguous items |
| 5 | Difficulty | Closed-book accuracy of gpt-oss-20b; with-passage accuracy is the "supported" share of axis 3 | Lower closed-book accuracy = relies on the passage |
| 6 | Redundancy / diversity | Mean pairwise Jaccard of stem content words inside one model's 4 items for a topic | Higher = more repetitive |
| 7 | Overlap with conditioned | For each unconditioned item, best Jaccard (stem + key) with conditioned items for the same passage | Do the two conditions ask about the same things? |

## Limits written down before looking at results
- All measures are automatic proxies. Word overlap (1, 6, 7) misses paraphrase; (3) and (4) lean on LLM answerers, and generators, answerers and verifiers come from one model family.
- (5) compares different contexts (passage vs none) and is only a rough difficulty proxy. No human difficulty data exists.
- 10 topics x 3 models x 4 items = 120 unconditioned items. Differences of a few points between cells are within noise; read the pooled patterns, not single cells.
- The Week 10 human rater audits a sample of these items; until that exists, nothing here is validated against human judgment (see `week10_prereg.md`).
