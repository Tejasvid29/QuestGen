# LLM review (Weeks 5-12)

Everything an LLM did to evaluate items, in one place. Prompt design: [judge_prompt_spec.md](judge_prompt_spec.md). Models and roles: [../models/models.md](../models/models.md).

## 1. QA round-trip (Weeks 5, 6, 9, 11, 12)
A QA model reads the passage (options shuffled, plus a "none of these" option from Week 8 on) and answers each item; the check is whether it picks the generator's key.
- Week 5 (answerer gpt-oss-120b): agreement 93-99% for gpt-oss and qwen, 47% for allam, 82% for RACE gold.
- Weeks 6-12 (answerer qwen3.8-27b): 90-100% for the three generators on zero-shot items, 92% on gold.
- **Validated against the human rater:** rho 0.58 vs composite, 0.70 vs answerability; kappa 0.66 vs acceptable. See [../human_review/](../human_review/).
- Agreement means a model concurs, not that the key is right. It is at ceiling for the strong models, so it separates a weak generator (allam) but not the others.

## 2. Structural checks (Week 9, no judge model): [structural_checks.csv](structural_checks.csv), figure 07
| source | items | round-trip | none supported | leakage | collision | length cue | closed-book |
|---|---:|---:|---:|---:|---:|---:|---:|
| gpt-oss-120b | 39 | 100% | 0% | 0% | 0% | 23% | 74% |
| gpt-oss-20b | 40 | 90% | 5% | 0% | 0% | 18% | 75% |
| qwen3.8-27b | 40 | 100% | 0% | 0% | 2% | 10% | 88% |
| RACE gold | 37 | 92% | 0% | 0% | 0% | 8% | 73% |
(allam and the few-shot rows have 1-3 items and are not interpretable.)
- No answer leakage anywhere and almost no option collisions. The visible difference is the **length cue** (key clearly the longest option): 18-23% for the two gpt-oss models vs 8% for gold.
- **Closed-book** (a small model picks the key without the passage) is 73-88% including gold, far above 25% chance, so it flags exam-style items in general and should not be used as a filter.
- Structural checks are reported unconditionally under the pre-registered policy.

## 3. LLM judge (Week 9): [judge_output_raw.txt](judge_output_raw.txt)
167 items (zero-shot items of the three generators, RACE gold, plus any other human-rated item) x 3 judges (gpt-oss-120b, gpt-oss-20b, qwen3.8-27b) x 2 option orders = 1,002 ratings, all parsed. The judge sees the Week 10 score guide verbatim and rates grammaticality, answerability, relevance 1-3, batched blind by passage.

- **Ceiling:** mean composite 2.90-2.99 of 3 for every judge. Items are almost all rated 3, so the judge discriminates little.
- **Position bias ([judge_position_bias.csv](judge_position_bias.csv)):** reversing the options changes a composite for 0-7% of items; mean absolute change 0.00-0.03. Negligible.
- **Self-preference ([judge_self_preference.csv](judge_self_preference.csv), figure 08):** a judge's score for its own model's items minus its score for others', relative to the other judges: gpt-oss-120b -0.008 [-0.023, +0.008]; gpt-oss-20b +0.031 [+0.003, +0.065]; qwen3.8-27b +0.028 [+0.005, +0.056]. Two CIs exclude zero but the effect is a few hundredths of a point.
- **Verbosity ([judge_verbosity.csv](judge_verbosity.csv)):** correlation with item length rho +0.04 to +0.10. Weak. (The prompt also instructs "do not reward length"; that instruction is not itself a control.)
- **Agreement between judges ([judge_agreement.csv](judge_agreement.csv)):** Spearman 0.24-0.37. Low, which together with the ceiling makes the individual scores weak evidence.
- **Against the human rater:** judge composite rho 0.52, judge answerability 0.63 (composite) and 0.86 (answerability). Clears the pre-registered rule, with the caveat that the judge sees the key and the 40 items contain few bad ones.

## 4. Bloom classifiers (Weeks 7, 11)
Two classifiers label each item blind to requested level and source: qwen3.8-27b (primary) and gpt-oss-120b (secondary). Agreement kappa 0.72 (80% exact) on 88 items; the secondary labelled 88 of 133. A first secondary, gpt-oss-20b, labelled whole batches "remember" (kappa 0.07) and was replaced. No human Bloom labels exist, so "level-control accuracy" means "the classifier agrees with the request". Used for Week 7 and the Week 11 comparison; its agreement was not checked on no-passage items.

## 5. Other LLM-assisted checks
| Check | Model(s) | Result | Reliability |
|---|---|---|---|
| Distractor plausibility, 1-3 (Week 8) | qwen3.8-27b | 1.61-1.72 per strategy; RACE 1.69 | Differences within noise; rater also wrote a third of the sets; no human check |
| Distractor collision (Week 8) | answerer with a "none" option | 3-8% | Counts items where the answerer no longer picks the key |
| Relevance, "off objective" (Week 12) | qwen3.8-27b | 2-8 items per condition | Not human-checked |
| "Disputed" closed-book facts (Weeks 11, 12) | the other two generators | 7 of 114 (Week 11) vs 0 (Week 12) on the same items | **Unstable; treat as unmeasured** |
| Topic naming (Week 11) | gpt-oss-120b | 10 topics | Topics read sensibly ("Earthquake Impacts in Haiti", "Urban Climate Mitigation") |

## Takeaways
1. LLM checks that look at the passage (round-trip, judge answerability) track a human rater; checks that compare wording (BLEU, ROUGE-L, BERTScore, copy) do not.
2. The judges are close to unbiased on position and verbosity, have a small self-preference, but disagree with each other and saturate near 3.
3. Anything that depends on one model's closed-book knowledge (hallucination, guessability) is the least reliable part of the harness.
