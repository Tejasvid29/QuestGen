# Week 9: judge prompt spec and bias probes

Implemented in `week9.py` (`JUDGE_PROMPT`, `run_judge`, `judge_report`). Aligned to the Week 4 rubric and to the exact score guide the Week 10 human rater uses (`week10.GUIDE`).

## Prompt
- **Task.** Given the passage and the numbered questions (each shown with options A-D and the marked key), return 1-3 for grammaticality, answerability and relevance per question, as JSON `{"ratings": [{"n", "grammaticality", "answerability", "relevance"}]}`.
- **Score guide.** Verbatim from the human packet: a 1 means the matching item code (I1, I2, I3, I5) applies.
- **Batching.** One call per passage and option order, all items of that passage in one blind, shuffled list (gold and generated interleaved, no model or condition labels). Temperature 0.
- **Verbosity instruction.** The prompt says "Rate independently; do not reward length". It is an instruction, not a control; see the probe below.

## Judges and pool
- Judges: `gpt-oss-20b`, `qwen3.8-27b` (`qg.JUDGES`). Add `gpt-oss-120b` after its daily cap resets.
- Pool: zero-shot items of the 3 generators + RACE gold for the 10 Week 10 passages + any other Week 10 item (~175 items), so every human-rated item has a judge score.

## Bias probes (all printed by `python week9.py judge`)
| Failure mode | Probe | Statistic |
|---|---|---|
| Position bias | Each item is judged twice, options in original and reversed order (key letter remapped) | mean composite per order, mean absolute change, share of items whose score changed, answerability when the key is shown at A vs D |
| Self-preference | Judges are also generators. For judge j: leniency on j's own items minus leniency on other models' items, each measured relative to the other judge(s) | difference-in-differences with a 95% bootstrap CI over passages |
| Verbosity | Spearman of composite vs item length in words; composite after removing the linear length trend | rho, slope per word, rank correlation raw vs length-controlled |
| Reliability | Spearman between judges' per-item composites | one value per judge pair |

## Use of the scores
`python week9.py attach` writes `judge_composite` and `judge_answerability` (mean over judges and both orders) to `week10/key.csv`. `python week10.py analyze` then tests them against the human ratings under the pre-registered rule: reported as a quality indicator only if |rho| >= 0.40 with a CI excluding 0. Otherwise they are descriptive and never used to rank models or prompts. Structural checks are reported regardless.

## Limits
Two judges from the generators' own family; self-preference can be measured only for models that judge. Verbosity is controlled statistically, not by rewriting items to equal length.
