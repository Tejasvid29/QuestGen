# Week 5: Baseline Results Table

**Setup.** The Week 3 generations: 20 RACE-high passages (5 per grade, 9–12), 4 Groq models, zero-shot vs 2-shot. Only valid items are scored, i.e. those that pass `validate_item` (4 distinct options, key A–D). Signals follow `week4_metrics_rubric.md` §3 and are computed by `evaluate.py`.

**Scope note.** The syllabus asks for "the full seed corpus" (~7,050 passages). We cannot run the full corpus with our limited resources: this project runs on the Groq free tier, so the baseline stays at the 20-passage sample: 4 models × 2 conditions × 7,050 passages is about 56k calls. The scoring code doesn't depend on corpus size, so a larger run only needs `PER_GRADE` raised in `generate.py`.

## Results

| model | condition | items | BLEU-4 | ROUGE-L | BERTScore F1 | copy | QA agrees with key |
|---|---|---:|---:|---:|---:|---:|---:|
| allam-2-7b | few_shot | 66 | 4.8 | 0.24 | 0.31 | 0.41 | 31/66 (47%) |
| allam-2-7b | zero_shot | 8 | 0.0 | 0.23 | 0.30 | 0.40 | 3/8 (38%) |
| gpt-oss-120b | few_shot | 80 | 6.2 | 0.25 | 0.32 | 0.37 | 78/80 (98%) |
| gpt-oss-120b | zero_shot | 79 | 6.3 | 0.25 | 0.29 | 0.38 | 77/79 (97%) |
| gpt-oss-20b | few_shot | 72 | 6.5 | 0.26 | 0.31 | 0.41 | 67/72 (93%) |
| gpt-oss-20b | zero_shot | 79 | 6.7 | 0.24 | 0.33 | 0.39 | 76/79 (96%) |
| qwen3.8-27b | few_shot | 80 | 5.4 | 0.27 | 0.34 | 0.44 | 79/80 (99%) |
| qwen3.8-27b | zero_shot | 80 | 7.2 | 0.27 | 0.32 | 0.43 | 78/80 (98%) |
| **gold (RACE)** | – | 72 | 5.3 | 0.28 | 0.32 | 0.38 | 59/72 (82%) |

- **BLEU-4**: corpus-level ×100, each stem against all gold stems of its passage.
- **ROUGE-L, BERTScore F1**: per-stem best match over gold stems, then averaged. BERTScore uses roberta-large, rescaled with the authors' baseline.
- **copy**: share of the stem's words found in order in its closest passage sentence.
- **QA**: `gpt-oss-120b` answers each item from the passage with options shuffled. The column is the share of its answers that match the generator's key (agreement, not proven correctness). 157 calls, none failed.
- **gold row**: each RACE question scored against the *other* RACE questions for the same passage (leave-one-out).

## What the table says

1. **The reference metrics can't separate models, conditions, or even humans from models.** Every row, including gold, sits at ROUGE-L 0.23–0.28 and BERTScore 0.29–0.34. Human-written RACE questions resemble each other no more than model questions resemble them. A passage supports many different good questions, and these metrics reward only the ones worded like a particular gold one, which is the limitation the Week 4 summary predicted from [9]. With about 80 items per row, gaps of 0.01–0.03 are within noise. No model ranking or zero-shot vs few-shot claim should rest on these columns.
2. **BLEU-4 is the least informative column.** allam zero-shot scores 0.0 because its 8 valid items share no 4-gram with any gold stem, not because they're unusually bad. The other rows (5–7) are about the same as gold's 5.3. BLEU is reported for comparison with the literature only.
3. **Copying is moderate everywhere and close to the human rate.** About 40% of each stem's words follow one passage sentence in order, for gold (0.38) and for models (0.37–0.44). qwen is slightly higher in both conditions. Part of the baseline is function words ("what", "the", "of") that match any sentence, so this column only means something relative to the gold row.
4. **Zero-shot vs few-shot.** On these signals, the only visible effect of few-shot is the Week 3 validity result: allam goes from 8 to 66 valid items. The similarity of the valid items barely moves.
5. **The QA column is the only one that separates models.** The answerer picks the generator's key 93–99% of the time for gpt-oss and qwen, but only **47% for allam** (3/8 zero-shot). Half of allam's valid-format items have a key the answerer disagrees with, so few-shot fixed allam's *format* (8 → 66 valid items) but not its *correctness*. Note the agreement check only covers items that passed format validation.
6. **The answerer agrees more with the models than with humans (82% on gold).** Two readings, which this data can't separate: RACE's inference-style questions and known label noise give the answerer more to disagree with, or the generated questions are easier and more lookup-style (consistent with the copy score and the Week 4 non-triviality criterion). `gpt-oss-120b` also answers its own questions (97–98%), so self-preference may inflate those two rows. Agreement means "a model concurs", not "the key is right": per Week 4, quality claims wait for the human rubric (Week 10).

## Design choices in `evaluate.py`

- **Best match over all gold stems** (from Week 4). Generated and gold questions don't pair up one-to-one, so each stem gets credit for the gold question it's closest to.
- **Leave-one-out gold row.** It isn't in the Week 4 plan, but without it the model numbers have nothing to be read against. It's what turns "ROUGE-L 0.25" into "the same as humans".
- **Copy check against single sentences, not the whole passage.** ROUGE-L against a 400-word passage is near 1 for any short stem, because almost any word sequence appears in order somewhere. Comparing with one sentence at a time measures lifting.
- **QA with shuffled options.** The generators rarely key D (gpt-oss: 0–6 of ~80). An answerer with its own position preferences could match that skew and look like it agrees. A fixed per-item shuffle, reproducible from the item's ID, removes that confound. The answerer still answers its own model's questions, so self-preference is not controlled here (it's a Week 9 bias probe).
- **ROUGE-L in ~15 lines of stdlib** rather than another dependency. BLEU uses `nltk`, which was already installed, and BERTScore uses `bert-score` (torch), which can't reasonably be reimplemented.
- **Outputs.** `scores.jsonl` holds one row per item with every signal, ready to join with human ratings in Week 10. `qa_answers.jsonl` caches answerer calls so reruns don't spend tokens.
- Skipped per Week 4: METEOR (adds little over ROUGE) and perplexity (fluency only).
