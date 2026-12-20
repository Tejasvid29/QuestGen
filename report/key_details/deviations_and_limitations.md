# Deviations from the syllabus and limitations

## Deviations (what we did differently, and why)
| Syllabus asks | What we did | Reason |
|---|---|---|
| Week 5: baseline on the full seed corpus (~7,050 passages) | 20 passages (Week 3 sample); Weeks 6-13 on 10 | Groq free tier: the full corpus is about 56k calls |
| Week 3: 3-4 models on "the server" | 4 Groq models; `allam-2-7b` dropped from Week 6 on | Lab server not used yet; allam has 4k context and 47% QA agreement |
| Week 10: about 100 rated items, second rater on 30 | 40 items, **one rater** | Only one reviewer available. No inter-rater agreement or Krippendorff's alpha is reported |
| Schema steps 3-4: label every distractor | **Dropped** (Amendment 1, 2026-12-20) | No more annotators. No human distractor labels; D1 => I3 cross-check impossible |
| Week 10: minutes per passage | Not recorded | Same |
| Week 7: classify produced Bloom level | LLM classifiers (two), no human Bloom labels | No annotators |
| Week 9: judge with cross-model judging | Three judges that are also generators, answerer and verifier roles from the same family | Free-tier model set |

## Operational notes
- gpt-oss-120b and qwen3.8-27b hit Groq's 200k tokens/day cap on the first full run (2026-11-29). The remaining stages ran after the reset on 2026-12-12; everything is cached, so the run was resumable.
- The second Bloom classifier was changed from `gpt-oss-20b` to `gpt-oss-120b` after 20b labelled whole batches "remember" (kappa 0.07 with qwen). 120b agrees with qwen at kappa 0.72 on the 88 items both labelled; the other 45 items got no usable label from 120b and have only the primary label.
- About 47% of CoT items arrived with "A." option prefixes; `qg.strip_letters` removes them before any check.

## Limitations (state these in any write-up)
- **One domain, one grade band, 10 passages (Weeks 6-13), 3 generators.** Cells are tens of items; differences of a few points are noise.
- **One human rater, 40 items.** Bootstrap CIs are wide. A failure to validate a signal means "no evidence at this sample size". The rater is a single person; the rater's background should be stated in the paper.
- **Same model family writes, answers, classifies and judges.** Self-preference is measured (small), not removed. qwen answers qwen's own items; gpt-oss-120b answered its own in Week 5.
- **LLM-assisted proxies, not labels:** Bloom level, grounding, "disputed" (hallucination), failure modes. Nobody fact-checked the no-passage items. The "disputed" flag found 7 of 114 items in Week 11 and 0 in Week 12 from the same items, so it is not stable and should be read as unmeasured.
- **The human rater scored RACE gold items too, and flagged 30% of them.** RACE has known label noise, so "gold" is not a guarantee of acceptability.
- **Possible contamination:** the models may have seen RACE in training.
- **Judges are at ceiling:** mean composite 2.90-2.99 of 3, so they discriminate little.
- The human-vs-generated comparison (70% vs 90% acceptable) is driven by `allam` items: the 17 items from the other three models were all acceptable.
- **Licensing:** RACE is for non-commercial research. Passages and gold items are not redistributed; `runs/` (which holds RACE-derived caches) is git-ignored.
