# Weeks 6-13: what was built, what ran, what it shows

All code is written, passes its offline self-checks (`python week13.py test`), and every stage has run except the human ratings of Week 10. The first run was cut short by Groq's free-tier daily token caps; after the reset (2026-12-12) the cached pipeline finished with `gpt-oss-120b` back as a third judge, verifier and second Bloom classifier. Roles are set in `qg.py`. To reproduce: `./run_weeks6to13.sh` (calls are cached in `runs/`).

**Sample.** The 10 Week 10 passages (Weeks 6, 9, 11-13); the first 6 for Bloom (Week 7) and distractors (Week 8). Generators: `gpt-oss-120b`, `gpt-oss-20b`, `qwen3.8-27b` (`allam-2-7b` dropped: 4k context, 47% QA agreement in Week 5). Qwen answers with the passage; `gpt-oss-20b` answers closed-book.

| Week | Deliverable | Code | Status |
|---|---|---|---|
| 6 | CoT generation vs baseline | `week6.py` | ran |
| 7 | Bloom-level control + accuracy | `week7.py` | ran |
| 8 | Distractor strategies + plausibility checks | `week8.py` | ran |
| 9 | Structural checks; LLM judge + bias probes; judge spec | `week9.py`, `week9_judge_spec.md` | ran; judge columns attached to `week10/key.csv` |
| 10 | Human validation | `week10.py` (existing) | **blocked on the human rater**: `week10/ratings.csv` is empty |
| 11 | Unconditioned generation + comparison design | `week11.py`, `week11_design.md` | ran |
| 12 | Failure-mode taxonomy + differences | `week12.py` | ran |
| 13 | Dataset, datasheet, test cases | `week13.py`, `week13_testcases.md`, `dataset/` | ran (486 items, 466 accepted) |
| 14 | Paper outline + figure list | `week14_paper_outline.md` | written |

## Week 6: chain-of-thought (key concept + objective, then the question)

| model | condition | valid items | QA agrees with key | copy | ROUGE-L |
|---|---|---:|---:|---:|---:|
| gpt-oss-120b | zero-shot | 39/40 | 100% | 0.36 | 0.26 |
| gpt-oss-120b | CoT | 40/40 | 100% | 0.36 | 0.22 |
| gpt-oss-20b | zero-shot | 40/40 | 95% | 0.38 | 0.23 |
| gpt-oss-20b | CoT | 40/40 | 100% | 0.41 | 0.22 |
| qwen3.8-27b | zero-shot | 40/40 | 100% | 0.42 | 0.26 |
| qwen3.8-27b | CoT | 40/40 | 92% | 0.39 | 0.23 |

Paired CoT minus zero-shot, 3 models pooled, 95% CI over passages: QA agreement -0.008 [-0.075, +0.034]; copy +0.002 [-0.028, +0.031]; ROUGE-L -0.025 [-0.053, +0.002]. CoT used 13% more tokens (34,347 vs 30,390).

**Reading.** No measurable effect. The QA check is at ceiling (92-100%), so it cannot show an improvement; the only visible movement is CoT stems resembling RACE's gold stems slightly less, and that interval touches zero. The reference metrics could not rank models or prompts in Week 5 either, so a flat result here says "no evidence of a difference at this sample size", not "CoT does nothing". The CoT objectives are all distinct per passage (4 concepts per passage in every cell). Whether the stated objective improves *pedagogical* alignment needs the human rating. Side finding: 56 of 120 CoT items arrived with "A." prefixes on the options (47%), which `qg.strip_letters` now removes before any check.

## Week 9a: structural checks (zero-shot items + gold, answerer `qwen3.8-27b`, closed-book `gpt-oss-20b`)

| source | items | round-trip | none supported | leakage | collision | length cue | closed-book |
|---|---:|---:|---:|---:|---:|---:|---:|
| gpt-oss-120b | 39 | 100% | 0% | 0% | 0% | 23% | 74% |
| gpt-oss-20b | 40 | 90% | 5% | 0% | 0% | 18% | 75% |
| qwen3.8-27b | 40 | 100% | 0% | 0% | 2% | 10% | 88% |
| gold (RACE) | 37 | 92% | 0% | 0% | 0% | 8% | 73% |

**Reading.** The structural checks barely separate models from RACE: no leakage anywhere, near-zero collisions, round-trip 90-100% against gold's 92%. The visible signal is `length cue` (key is the clearly longest option): 18-23% for the two gpt-oss models vs 8% for gold, a known LLM-generated-MCQ habit. The `closed-book` column is high everywhere including gold (73%, chance is 25%): a small model answers most items without the passage, so this proxy flags too much to use as a filter and is only meaningful relative to gold. Qwen's own items are checked by qwen (self-agreement caveat from Week 5).

## Week 11: unconditioned vs passage-conditioned (topic only vs passage)

| model | condition | items | sentence coverage | supported by passage | source-absent | closed-book acc | disputed | redundancy | overlap w/ conditioned |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gpt-oss-120b | zero-shot | 39 | 69% | 100% | 0% | 82% | - | 0.05 | - |
| gpt-oss-120b | no passage | 38 | 44% | 13% | 87% | 92% | 3% | 0.09 | 0.11 |
| gpt-oss-20b | zero-shot | 40 | 63% | 92% | 0% | 72% | - | 0.04 | - |
| gpt-oss-20b | no passage | 40 | 40% | 15% | 82% | 92% | 5% | 0.09 | 0.12 |
| qwen3.8-27b | zero-shot | 40 | 69% | 100% | 0% | 85% | - | 0.05 | - |
| qwen3.8-27b | no passage | 36 | 43% | 19% | 81% | 89% | 11% | 0.10 | 0.11 |

Bloom level (primary classifier `qwen3.8-27b`, models pooled): zero-shot remember 69 / understand 25 / apply 0 / analyze 6 (n=96); no passage remember 21 / understand 23 / apply 48 / analyze 8 (n=90). Topics were derived from the passages, e.g. "Earthquake Impacts in Haiti", "Urban Climate Mitigation".

**Reading (descriptive).**
- **What the passage contributes.** With no passage, only 13-19% of items are supported by the passage's content and 81-87% are about things it never says; the two sets barely overlap (best-match Jaccard about 0.11). The unconditioned set is textbook-style general knowledge ("which platform is most used by teenagers: TikTok"), the conditioned set tests what the passage actually states.
- **Coverage is a weak measure here.** The no-passage items still "touch" 40-44% of passage sentences because topic words ("English", "China", "earthquake") match; the with-passage check (13-19% supported) is the better grounding number. Treat axis 1 as an upper bound for unconditioned coverage.
- **Cognitive level shifts**, but be careful: the classifier labels 48% of no-passage items "apply", versus 0% of conditioned ones. Its definition of apply ("use information in a situation the passage does not describe") fits no-passage items by construction, so part of this is the measuring instrument. The two Week 7 classifiers agree at kappa 0.72 on Bloom-targeted items, but that was not checked on no-passage items.
- **Hallucination.** 3-11% of unconditioned items are disputed by every other verifier, a lower bound, and not a stable one: the same flag found 0 of the same 114 items in Week 12 when the verifiers saw a different batch (see Week 12). Unconditioned sets are about twice as redundant as conditioned ones (0.09-0.10 vs 0.04-0.05): without a passage to anchor them, models reuse the same sub-topics.
- **Difficulty.** Closed-book accuracy is higher for the no-passage set (89-92% vs 72-85%). These items are easier to answer from knowledge, as expected; conditioned items are not hard either (72-85% answerable without the passage), the same "too guessable" pattern as in Week 9a.
- The failure taxonomy per model is in the Week 12 section.

## Week 7: Bloom-level control (6 passages x 3 models x 4 levels x 2 items = 133 valid items)

Requested vs produced level, labelled blind by `qwen3.8-27b` (primary) and `gpt-oss-120b` (secondary):

| requested | remember | understand | apply | analyze | recall |
|---|---:|---:|---:|---:|---:|
| remember | 33 | 1 | 0 | 0 | 97% |
| understand | 9 | 22 | 0 | 2 | 67% |
| apply | 0 | 0 | 32 | 0 | 100% |
| analyze | 1 | 3 | 0 | 30 | 88% |

Primary classifier: 88% exact, 95% within one level (chance 25%); by generator 92% (120b), 81% (20b), 92% (qwen). Secondary classifier: 75% exact on the 88 items it labelled. The classifiers agree on 80% of those 88 (kappa 0.72).

**Reading.** Prompting for a tier works by the classifiers' judgment, best for apply and remember, weakest for understand (a third of "understand" items come out as plain recall). Without a request, the zero-shot baseline is 71% remember, 25% understand, 0% apply and 4% analyze, while RACE's own questions are 29 / 43 / 5 / 24: models default to lookup questions and humans ask more inference. Caveats: no human Bloom labels exist, qwen both generates and classifies (37 items), and the secondary classifier labelled only 88 of 133 items (some replies had the wrong length). A first secondary classifier, `gpt-oss-20b`, was dropped: it labelled whole batches "remember" (kappa 0.07 with qwen).

## Week 8: distractor strategies (6 passages x 2 RACE questions, 144 generated sets, all valid)

| strategy | sets | collision | closed-book acc | format cue | plausibility (1-3) |
|---|---:|---:|---:|---:|---:|
| plain | 36 | 6% | 58% | 3% | 1.66 |
| near-miss | 36 | 8% | 53% | 3% | 1.72 |
| misconception | 36 | 8% | 72% | 17% | 1.65 |
| wrong-unit | 36 | 3% | 56% | 6% | 1.61 |
| RACE gold | 12 | 8% | 58% | 0% | 1.69 |

**Reading.** The strategies are close to each other and to RACE's own distractors on everything but one column: misconception distractors raise closed-book accuracy (72% vs 53-58%, i.e. the item is *easier* to guess) and show the most format cues (17%), so they are the least useful of the four. Near-miss is nominally the most plausible (1.72) and the easiest to defend, but 1.61-1.72 differences with 12 items per cell are noise. Plausibility is rated by qwen, which also wrote a third of the sets.

## Week 9b: LLM judge and bias probes (167 items x 3 judges x 2 option orders, all 1,002 ratings usable)

- **Ceiling.** Mean composite is 2.90-2.99 of 3 for every judge, so the judge hardly discriminates; items are almost all "3".
- **Position bias:** negligible. Reversing the options changes a score for 0-7% of items; mean absolute change 0.00-0.03.
- **Self-preference:** small. Relative to the other judges, `gpt-oss-20b` scores its own items +0.031 higher [+0.003, +0.065] and `qwen3.8-27b` +0.028 [+0.005, +0.056]; `gpt-oss-120b` -0.008 [-0.023, +0.008]. On a 1-3 scale that is a few hundredths, though two CIs exclude zero.
- **Verbosity:** length correlates weakly (rho +0.04 to +0.10); removing the length trend barely moves the ranking for qwen (0.72) but moves it more for 20b (0.19) and 120b (0.50), which says little because scores have almost no spread.
- **Agreement between judges:** Spearman 0.24-0.37, low. Together with the ceiling, these scores are weak evidence of quality, which is why the pre-registered rule keeps them descriptive until the human ratings validate them.

## Week 12: failure modes per model and condition (353 items)

| condition | items | unanswerable | factually wrong | leakage | trivially guessable | off-objective | source-absent | clean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| zero-shot | 119 | 2 | 1 | 0 | 55 | 2 | n/a | 61 |
| CoT | 120 | 7 | 2 | 0 | 52 | 5 | n/a | 62 |
| no passage | 114 | n/a | 0 | 1 | 37 | 8 | 98 | 10 |

**Reading.**
- **Conditioned items rarely fail structurally** (unanswerable, wrong key, leakage together under 10%). CoT has slightly more unanswerable items (7 vs 2: 4 qwen, 3 gpt-oss-20b), consistent with Week 6's "no gain".
- **"Trivially guessable" dominates (about 45% of conditioned items)**: two small models both pick the key without the passage. It is a proxy for "answerable from general knowledge or test-taking cues" and was equally high for RACE's own items in Week 9 (73%), so it flags exam-style items in general, not a generator defect.
- **The no-passage set fails mainly by being off-source** (98 of 114 are not supported by the passage; 8 are off-topic by the topic judge), which is a mismatch of purpose rather than an error. It contains almost no key-contradicted items by the cross-model check.
- **Hallucination is not measurable this way.** The "disputed by every other verifier" flag marked 7 of 114 no-passage items in Week 11 but 0 in Week 12, with the same items and models; the only difference was the batch of items shown to the verifier. The flag is not stable, so the "factually wrong" count for no-passage items should be read as unmeasured, not as zero. A human fact-check of a sample is needed.
- The conditioned set is not obviously narrower than it should be: conditioned items touch 63-69% of passage sentences by the (crude) word-overlap measure. Whether they miss important concepts needs the human rater.

## Week 13: dataset and datasheet
`python week13.py build` wrote `dataset/questgen_v0.jsonl` (+ `.csv`) and `dataset/datasheet.md`: 486 items (zero-shot 119, CoT 120, no-passage 114, Bloom 133), 466 accepted and 20 rejected (16 not recoverable from the passage, 4 option collisions, 1 leakage). No passage text or RACE gold items are included. `human_validated` is False for every row. Test cases are in `week13_testcases.md`.

## Still open
- **Week 10:** the 40 item ratings are in `week10/ratings.csv` (one rater). **Distractor labelling was dropped** for lack of annotators (Amendment 1 in `week10_prereg.md`), so there is no human check of the Week 8 distractors. Next: `python week10.py analyze`. Only signals with |rho| >= 0.40 and a CI excluding 0 may be called quality indicators (`week10_prereg.md`). Until then **no automatic or judge signal is validated against human judgment**, and nothing above ranks models or prompts.
- A human fact-check of a sample of no-passage items (the hallucination measure above is unreliable).
- Week 15: the paper draft.
