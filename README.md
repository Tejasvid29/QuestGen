# QuestGen

Does the way we prompt an LLM change how well its generated questions test passage comprehension?
QuestGen generates multiple-choice reading comprehension questions for grades 9–12 from RACE passages [3]
with several open-weight LLMs and compares generation methods against the RACE gold questions, then checks
how far automatic metrics and LLM judges agree with a human rater. Numbers in brackets refer to the [References](#references) section.

CS 180 research project, San Jose State University, Fall 2026. Small-scale by design: tens of passages, free-tier APIs.

## Repository

| File | What it is |
|---|---|
| `generate_seed_corpus.py` | Week 1: builds the seed corpus from RACE-high |
| `generate.py` | Week 3: baseline generation pipeline (zero-shot vs few-shot) |
| `week4_metrics_rubric.md` | Week 4: automatic metrics for QG, their limits, and the human quality rubric |
| `evaluate.py` | Week 5: scores generations (BLEU-4, ROUGE-L, BERTScore, copy, QA answerability) |
| `week5_results.md` | Week 5: baseline results table and discussion |
| `qg.py` | Weeks 6-13: shared helpers (sample, cached LLM calls, answerer, item parsing) |
| `week6.py` ... `week9.py`, `week11.py` ... `week13.py` | Weeks 6-13 code (CoT, Bloom control, distractors, evaluation harness, open-ended comparison, failure taxonomy, dataset) |
| `week10.py`, `week10_prereg.md` | Week 10 human validation (sample, packet, analysis, pre-registered rule) |
| `weeks6-13_results.md` | Weeks 6-13 results and what is still pending |
| `run_weeks6to13.sh` | runs Weeks 6-13 in order; resumable |
| `report/` | Full experiment report: figures, models, results, human review, LLM review, key details |
| `dataset/` | Final question set (486 items) and datasheet [22] |

Data files (`seed_corpus.json1`) are not tracked: RACE is for non-commercial research use only, and the corpus is fully reproducible from the script.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install datasets textstat pandas
python generate_seed_corpus.py     # writes seed_corpus.json1
export GROQ_API_KEY=...            # free key from console.groq.com
```

`generate.py` uses only the Python standard library. `evaluate.py` also needs `pip install nltk bert-score` (pulls torch; first run downloads roberta-large, ~1.4 GB).

## Progress

### Week 1: Seed corpus
- **Target audience:** grades 9–12. **Source dataset:** RACE-high (Lai et al., 2017) [3], chosen over LearningQ [1] and SQuAD [2] (SciQ [13] is science-only) because its passages and multiple-choice questions come from English exams for Chinese middle and high school students and are graded by difficulty.
- **Cleaning:** removed exact-duplicate passages across splits, removed questions that refer to underlined text, and dropped passages left with fewer than 2 questions.
- **Grade filter:** assigned each passage a Flesch-Kincaid grade and kept grades 9–12.
- **Size:** about 7,050 passages (7,042 in the original build, 7,056 on the latest rebuild, probably from small upstream dataset changes).

### Week 2: Annotation schema
- Pilot guidelines for labeling RACE and generated MCQs against one acceptability standard.
- Item codes I1–I5 and distractor codes D1–D4, based on Mitkov & Ha (2003) [5] and Kurdi et al. (2020) [4].

### Week 3: Baseline generation pipeline
- **Input and output** (neural QG as a passage-to-question task, cf. Du et al. [6]): a passage in, 4 MCQs out, in RACE format: `{question, options[4], answer}`. Generated items can go straight into the blinded annotation pilot.
- **Models (Groq free tier):**

| Model | Notes |
|---|---|
| `openai/gpt-oss-20b`, `openai/gpt-oss-120b` | reasoning on at `low` (can't be disabled) |
| `qwen/qwen3.8-27b` | reasoning off |
| `allam-2-7b` | no reasoning, 4k context |

- **Conditions:** zero-shot vs 2-shot.
  - The few-shot examples are gold RACE items from 2 short passages, given as earlier chat turns.
  - Those 2 passages are excluded from the sample.
  - The instructions are identical in both conditions.
- **Sample:** 20 passages, 5 per grade 9–12, with a fixed seed (42).

```bash
python generate.py          # writes generations.jsonl; resumable, so rerun after hitting the daily token cap
python generate.py stats    # prompt-comparison table
python generate.py test     # offline self-check
```

`stats` reports these, per model and condition:
- parse rate
- valid 4-option items
- duplicate stems
- stem copying from the passage (4-gram overlap)
- tokens per call
- answer-letter distribution

### Week 4: Metrics and rubric
`week4_metrics_rubric.md` covers:
- **Metrics:** BLEU, ROUGE, METEOR, BERTScore [8], perplexity and QA-based evaluation (QuestEval [9]), with their known limits for question generation [7].
- **Rubric:** a 1–3 human quality rubric (answerability, relevance, grammaticality, non-triviality), mapped to the Week 2 codes.

### Week 5: Evaluation
```bash
python evaluate.py          # writes scores.jsonl + qa_answers.jsonl, prints the results table
python evaluate.py test     # offline self-check
```
**Scope limitation:** the syllabus calls for the full seed corpus (~7,050 passages), but we can't run that with our limited resources (Groq free tier, about 56k calls for 4 models × 2 conditions). Week 5 runs on the same 20-passage sample as Week 3; the code scales by raising `PER_GRADE` in `generate.py`.

Results and discussion in `week5_results.md`. Headline: the reference metrics (BLEU/ROUGE-L/BERTScore [8]) score the models and RACE's own gold questions at the same level, so they can't rank models or prompts. The QA check, a simple version of the QA-based evaluation in [9], does separate them: the answerer agrees with the key 93–99% for gpt-oss/qwen but 47% for allam.

### Weeks 6-14
Code and results for every week through 14 are in place and tested offline (`python week13.py test`); they run on the 10 Week 10 passages with 3 generators. Findings: `weeks6-13_results.md` and the full [`report/`](report/README.md). Calls are cached in `runs/`, so `./run_weeks6to13.sh` can be rerun after a rate-limit stop without repeating work.

Literature each week builds on: Week 6 chain-of-thought prompting [10]; Week 7 the revised Bloom's taxonomy [11]; Week 8 distractor generation for reading-comprehension questions [12] and SciQ's distractor design [13]; Week 9 round-trip consistency [14], LLM-as-a-judge and its position and self-preference biases [15-18]; Week 10 inter-coder agreement [19]; Week 11 synthetic instruction generation [20] and "Google-proof" question design, which motivates our closed-book guessability check [21]; Week 13 datasheets [22].

| Week | Does | Entry point |
|---|---|---|
| 6 | CoT (concept + objective first) vs baseline [10] | `python week6.py run && python week6.py compare` |
| 7 | Bloom-tier control, requested vs produced level [11] | `python week7.py run && python week7.py report` |
| 8 | Distractor strategies + plausibility checks [12, 13] | `python week8.py run && python week8.py report` |
| 9 | Structural checks (round-trip answerability [14]); LLM judge with position [16], self-preference [17] and verbosity probes (`week9_judge_spec.md`) [15, 18] | `python week9.py structural|judge|attach` |
| 10 | Human validation, one rater, pre-registered rule; agreement statistics per [19] | `python week10.py sample|reveal|analyze` |
| 11 | Unconditioned generation + comparison design (`week11_design.md`) [20, 21] | `python week11.py run && python week11.py compare` |
| 12 | Six-mode failure taxonomy per model per condition | `python week12.py run && python week12.py report` |
| 13 | Dataset (`dataset/`), datasheet [22], test cases (`week13_testcases.md`) | `python week13.py build|test` |
| 14 | Paper outline, claims, figure list | `week14_paper_outline.md` |

Week 10 human ratings are in (one rater, 40 items; the distractor labelling step was dropped for lack of annotators, see `week10_prereg.md`). Against that rater, the QA round-trip check and the judge scores clear the pre-registered rule (|rho| >= 0.40, CI excluding 0); BLEU, ROUGE-L, BERTScore and copy do not. Only one rater means no inter-rater agreement was measured, so [19] could be applied only to the signal-vs-human comparison. Not done: Week 15 (the paper).

## Deploying on the SJSU lab server
1. `git clone` the repo, then `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`. Weeks 6-13 need only the standard library; the packages are for the corpus build and the Week 5 metrics.
2. Rebuild the corpus (RACE is not redistributed): `python generate_seed_corpus.py` -> `seed_corpus.json1`.
3. Point the code at the server's OpenAI-compatible API (vLLM, Ollama, ...): copy `.env.example` to `.env` and set `QG_API_URL` and `QG_API_KEY`. Without them it uses Groq (`GROQ_API_KEY`).
4. Set the models the server has: `MODELS` in `generate.py` (model name -> extra request params, e.g. `{}`; `reasoning_effort` is Groq/gpt-oss specific) and the role lists in `qg.py` (`GEN_MODELS`, `ANSWERER`, `WEAK`, `VERIFIERS`, `CLASSIFIERS`, `JUDGES`).
5. `python qg.py check` confirms the endpoint, the data files and one call per model. `python week13.py test` runs all offline self-checks.
6. `./run_weeks6to13.sh`. A self-hosted server has no daily token cap, so the full run is minutes to hours, and `PER_GRADE` in `generate.py` can be raised to scale Week 3/5 past 20 passages.

Caches in `runs/` are keyed by model name; switching models re-runs only the calls those models answer. `week10/` holds the human-rating files; keep `key.csv` away from the rater.

## References
Numbering follows the CS 180 syllabus.

[1] Chen, G., Yang, J., Hauff, C., Houben, G. *LearningQ: A Large-scale Dataset for Educational Question Generation.* ICWSM 2018. https://github.com/AngusGLChen/LearningQ
[2] Rajpurkar, P., Zhang, J., Lopyrev, K., Liang, P. *SQuAD: 100,000+ Questions for Machine Comprehension of Text.* https://arxiv.org/abs/1606.05250
[3] Lai, G., Xie, Q., Liu, H., Yang, Y., Hovy, E. *RACE: Large-scale ReAding Comprehension Dataset From Examinations.* https://arxiv.org/abs/1704.04683
[4] Kurdi, G., Leo, J., Parsia, B., Sattler, U., Al-Emari, S. *A Systematic Review of Automatic Question Generation for Educational Purposes.* International Journal of Artificial Intelligence in Education, 2020. https://link.springer.com/article/10.1007/s40593-019-00186-y
[5] Mitkov, R., Ha, L.A. *Computer-Aided Generation of Multiple-Choice Tests.* HLT-NAACL Workshop on Building Educational Applications, 2003.
[6] Du, X., Shao, J., Cardie, C. *Learning to Ask: Neural Question Generation for Reading Comprehension.* https://arxiv.org/abs/1705.00106
[7] *Large Language Model Evaluation in '26: 10+ Metrics & Methods.* https://research.aimultiple.com/large-language-model-evaluation/
[8] Zhang, T., Kishore, V., Wu, F., Weinberger, K.Q., Artzi, Y. *BERTScore: Evaluating Text Generation with BERT.* https://arxiv.org/abs/1904.09675
[9] Scialom, T., et al. *QuestEval: Summarization Asks for Fact-based Evaluation.* https://arxiv.org/abs/2103.12693
[10] Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., Chi, E., Le, Q., Zhou, D. *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models.* https://arxiv.org/abs/2201.11903
[11] Anderson, L.W., Krathwohl, D.R. (eds.) *A Taxonomy for Learning, Teaching, and Assessing: A Revision of Bloom's Taxonomy of Educational Objectives.* Longman, 2001.
[12] Gao, Y., Bing, L., Li, P., King, I., Lyu, M.R. *Generating Distractors for Reading Comprehension Questions from Real Examinations.* https://arxiv.org/abs/1809.02768
[13] Welbl, J., Liu, N.F., Gardner, M. *Crowdsourcing Multiple Choice Science Questions (SciQ).* https://arxiv.org/abs/1707.06209
[14] Alberti, C., Andor, D., Pitler, E., Devlin, J., Collins, M. *Synthetic QA Corpora Generation with Roundtrip Consistency.* https://arxiv.org/abs/1906.05416
[15] Zheng, L., et al. *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* https://arxiv.org/abs/2306.05685
[16] Wang, P., Li, L., Chen, L., et al. *Large Language Models are not Fair Evaluators.* https://arxiv.org/abs/2305.17926
[17] Panickssery, A., Bowman, S.R., Feng, S. *LLM Evaluators Recognize and Favor Their Own Generations.* https://arxiv.org/abs/2404.13076
[18] Gu, J., et al. *A Survey on LLM-as-a-Judge.* https://arxiv.org/abs/2411.15594
[19] Artstein, R., Poesio, M. *Inter-Coder Agreement for Computational Linguistics.* Computational Linguistics, 34(4), 2008. https://aclanthology.org/J08-4004/
[20] Wang, Y., Kordi, Y., Mishra, S., et al. *Self-Instruct: Aligning Language Models with Self-Generated Instructions.* https://arxiv.org/abs/2212.10560
[21] Rein, D., et al. *GPQA: A Graduate-Level Google-Proof Q&A Benchmark.* https://arxiv.org/abs/2311.12022
[22] Gebru, T., et al. *Datasheets for Datasets.* https://arxiv.org/abs/1803.09010
