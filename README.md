# QuestGen

Does the way we prompt an LLM change how well its generated questions test passage comprehension?
QuestGen generates multiple-choice reading comprehension questions for grades 9–12 from RACE passages
with several open-weight LLMs and compares generation methods against the RACE gold questions.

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
- **Target audience:** grades 9–12. **Source dataset:** RACE-high (Lai et al., 2017).
- **Cleaning:** removed exact-duplicate passages across splits, removed questions that refer to underlined text, and dropped passages left with fewer than 2 questions.
- **Grade filter:** assigned each passage a Flesch-Kincaid grade and kept grades 9–12.
- **Size:** about 7,050 passages (7,042 in the original build, 7,056 on the latest rebuild, probably from small upstream dataset changes).

### Week 2: Annotation schema
- Pilot guidelines for labeling RACE and generated MCQs against one acceptability standard.
- Item codes I1–I5 and distractor codes D1–D4, based on Mitkov & Ha (2003) and Kurdi et al. (2020).

### Week 3: Baseline generation pipeline
- **Input and output:** a passage in, 4 MCQs out, in RACE format: `{question, options[4], answer}`. Generated items can go straight into the blinded annotation pilot.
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
- **Metrics:** BLEU, ROUGE, METEOR, BERTScore, perplexity and QA-based evaluation, with their known limits for question generation.
- **Rubric:** a 1–3 human quality rubric (answerability, relevance, grammaticality, non-triviality), mapped to the Week 2 codes.

### Week 5: Evaluation
```bash
python evaluate.py          # writes scores.jsonl + qa_answers.jsonl, prints the results table
python evaluate.py test     # offline self-check
```
**Scope limitation:** the syllabus calls for the full seed corpus (~7,050 passages), but we can't run that with our limited resources (Groq free tier, about 56k calls for 4 models × 2 conditions). Week 5 runs on the same 20-passage sample as Week 3; the code scales by raising `PER_GRADE` in `generate.py`.

Results and discussion in `week5_results.md`. Headline: the reference metrics (BLEU/ROUGE-L/BERTScore) score the models and RACE's own gold questions at the same level, so they can't rank models or prompts. The QA check does separate them: the answerer agrees with the key 93–99% for gpt-oss/qwen but 47% for allam.

### Weeks 6-14
Code and results for every week through 14 are in place and tested offline (`python week13.py test`); they run on the 10 Week 10 passages with 3 generators. Findings: `weeks6-13_results.md`. Calls are cached in `runs/`, so `./run_weeks6to13.sh` can be rerun after a rate-limit stop without repeating work.

| Week | Does | Entry point |
|---|---|---|
| 6 | CoT (concept + objective first) vs baseline | `python week6.py run && python week6.py compare` |
| 7 | Bloom-tier control, requested vs produced level | `python week7.py run && python week7.py report` |
| 8 | Distractor strategies + plausibility checks | `python week8.py run && python week8.py report` |
| 9 | Structural checks; LLM judge with position, self-preference and verbosity probes (`week9_judge_spec.md`) | `python week9.py structural|judge|attach` |
| 10 | Human validation (needs the rater) | `python week10.py sample|reveal|analyze` |
| 11 | Unconditioned generation + comparison design (`week11_design.md`) | `python week11.py run && python week11.py compare` |
| 12 | Six-mode failure taxonomy per model per condition | `python week12.py run && python week12.py report` |
| 13 | Dataset (`dataset/`), datasheet, test cases (`week13_testcases.md`) | `python week13.py build|test` |
| 14 | Paper outline, claims, figure list | `week14_paper_outline.md` |

Not done: Week 10's human ratings (only the rater can supply them), so no automatic or judge signal is validated yet, and Week 15 (the paper).

## Deploying on the SJSU lab server
1. `git clone` the repo, then `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`. Weeks 6-13 need only the standard library; the packages are for the corpus build and the Week 5 metrics.
2. Rebuild the corpus (RACE is not redistributed): `python generate_seed_corpus.py` -> `seed_corpus.json1`.
3. Point the code at the server's OpenAI-compatible API (vLLM, Ollama, ...): copy `.env.example` to `.env` and set `QG_API_URL` and `QG_API_KEY`. Without them it uses Groq (`GROQ_API_KEY`).
4. Set the models the server has: `MODELS` in `generate.py` (model name -> extra request params, e.g. `{}`; `reasoning_effort` is Groq/gpt-oss specific) and the role lists in `qg.py` (`GEN_MODELS`, `ANSWERER`, `WEAK`, `VERIFIERS`, `CLASSIFIERS`, `JUDGES`).
5. `python qg.py check` confirms the endpoint, the data files and one call per model. `python week13.py test` runs all offline self-checks.
6. `./run_weeks6to13.sh`. A self-hosted server has no daily token cap, so the full run is minutes to hours, and `PER_GRADE` in `generate.py` can be raised to scale Week 3/5 past 20 passages.

Caches in `runs/` are keyed by model name; switching models re-runs only the calls those models answer. `week10/` holds the human-rating files; keep `key.csv` away from the rater.

## References
- Lai et al. 2017, *RACE: Large-scale ReAding Comprehension Dataset From Examinations*. arXiv:1704.04683
- Kurdi et al. 2020, *A Systematic Review of Automatic Question Generation for Educational Purposes*. IJAIED
- Mitkov & Ha 2003, *Computer-Aided Generation of Multiple-Choice Tests*
