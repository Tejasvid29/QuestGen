# Models, roles and settings

All models were served through the Groq free tier (OpenAI-compatible chat API). Settings below are in `generate.py` (`MODELS`) and `qg.py` (role lists).

| Model | Generator | Reasoning setting | Context | Notes |
|---|---|---|---|---|
| `openai/gpt-oss-120b` | yes (Weeks 3, 6, 7, 8, 11) | `reasoning_effort: low` (cannot be disabled) | long | Strongest; Week 5 answerer; judge, verifier, secondary Bloom classifier, topic namer |
| `openai/gpt-oss-20b` | yes | `reasoning_effort: low` | long | Closed-book "guessable" answerer (`qg.WEAK`); judge, verifier |
| `qwen/qwen3.8-27b` | yes | `reasoning_effort: none` | long | Passage answerer (`qg.ANSWERER`), primary Bloom classifier, relevance and plausibility rater, judge, verifier |
| `allam-2-7b` | Weeks 3 and 5 only | none | 4k | Dropped from Week 6: 8 valid items zero-shot, 47% QA agreement with its own keys |

## Request settings
- Generation: temperature 0.7, seed 42, JSON-object response format, 4 questions per call (2 per call for Bloom items), system prompt "You write multiple-choice reading comprehension questions for high school students (grades 9-12)."
- Judges, answerers, classifiers, verifiers: temperature 0.
- Few-shot: 2 gold RACE items from 2 short passages (at most 250 words), as earlier chat turns; the same instruction text as zero-shot.
- Option order shown to every answerer is shuffled with a per-item seed, so an answerer's letter preferences cannot line up with a generator's (gpt-oss almost never keys D).

## Roles by stage
| Role | Model(s) | Used in |
|---|---|---|
| Question generator | gpt-oss-120b, gpt-oss-20b, qwen3.8-27b (+ allam in Week 3) | Weeks 3, 6, 7, 8, 11 |
| Passage answerer (round-trip, with a "none" option) | qwen3.8-27b (gpt-oss-120b in Week 5) | Weeks 5, 6, 8, 9, 11, 12 |
| Closed-book answerer | gpt-oss-20b | Weeks 8, 9 |
| Closed-book verifiers ("disputed" facts) | all three generators, excluding the item's own generator | Weeks 11, 12 |
| Bloom classifiers | qwen3.8-27b (primary), gpt-oss-120b (secondary) | Weeks 7, 11 |
| LLM judge (rubric scores) | gpt-oss-120b, gpt-oss-20b, qwen3.8-27b, each with options in both orders | Week 9 |
| Distractor plausibility rater | qwen3.8-27b (one passage by gpt-oss-120b before the switch) | Week 8 |
| Topic namer for no-passage prompts | gpt-oss-120b | Week 11 |
| Relevance rater ("off objective") | qwen3.8-27b | Week 12 |
| Human rater | one person (A1) | Week 10 |

## Self-grading overlap (read with the results)
Every generator is also a judge and a verifier, and qwen answers and classifies its own items. Week 9 measures the effect on judge scores (about +0.03 on a 1-3 scale for gpt-oss-20b and qwen); it is not removed elsewhere.

## Tokens
Cached calls only; see [tokens_by_stage.csv](tokens_by_stage.csv) and [figure 14](../figures/fig14_tokens_by_stage.png). Generation is cheap (about 60k tokens per model for Week 3 and 5-25k for each later stage); the checks dominate: 156k-195k tokens per model for answering, 43k-65k for Bloom classification, about 50k per judge. Groq's free tier allows 200k tokens per day per model, which is what stopped the first full run.
