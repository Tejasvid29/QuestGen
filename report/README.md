# QuestGen experiment report

Does the way we prompt an LLM change how well its generated multiple-choice questions test passage comprehension, and how far can automatic signals stand in for human judgment? This folder collects everything from the experiments (Weeks 1-14), one topic per folder.

| Folder | What is in it |
|---|---|
| [key_details/](key_details/) | Overview and design, setup and sample, deviations and limitations, reproducibility, the datasheet, the Week 4 metrics/rubric |
| [models/](models/) | The models, their roles and settings, token use per stage |
| [results/](results/) | Week-by-week results with tables (CSV) |
| [human_review/](human_review/) | The one-rater human validation: protocol, pre-registration, ratings, summary, signal-vs-human analysis |
| [llm_review/](llm_review/) | LLM-as-judge, structural checks, LLM classifiers and verifiers, bias probes |
| [figures/](figures/) | 14 PNG figures (index below) |

Reference list (numbered as in the CS 180 syllabus): [../README.md#references](../README.md#references).

Rebuild tables and figures: `python report/build_report.py` (needs the cached `runs/` folder; see `key_details/reproducibility.md`).

## The five findings that matter
1. **Reference-overlap metrics (BLEU, ROUGE-L, BERTScore) cannot separate models, prompts, or models from RACE's human-written questions** (Week 5), and they do not track human judgment (rho about 0 on the 40 human-rated items).
2. **Prompting changes format, not quality, beyond the weakest model.** Few-shot took `allam-2-7b` from 8 to 66 valid items but its answers still disagree with its own keys about half the time. Chain-of-thought showed no measurable effect (Week 6).
3. **Three signals clear the pre-registered rule against the human rater: the QA round-trip check and the two judge scores** (rho 0.52-0.86). The word-overlap signals do not. One rater, 40 items, so intervals are wide.
4. **Passage-free questions are a different kind of item, not a worse version**: 81-87% concern things the passage never says, they are about twice as repetitive, and 48% are "apply"-level versus 0% of passage-based items. Their factual accuracy is not reliably measured.
5. **The human rater found every item from the three working generators acceptable (17/17)** and flagged 6 of 20 RACE gold items (4 of them for more than one defensible answer). The two generated items the rater rejected came from the dropped model `allam-2-7b`.

## Figure index
| Figure | Shows |
|---|---|
| fig01 | Week 3 valid items, zero-shot vs 2-shot |
| fig02 | Week 5 baseline signals, models vs gold |
| fig03, fig04 | Week 6 CoT vs zero-shot, and paired difference with CI |
| fig05 | Week 7 requested vs produced Bloom level |
| fig06 | Week 8 distractor strategies |
| fig07 | Week 9 structural checks |
| fig08 | Week 9 judge self-preference |
| fig09 | Week 10 each signal vs human score, with the 0.40 line |
| fig10, fig11 | Human score distributions, gold vs generated; judge vs human |
| fig12 | Week 11 conditioned vs no-passage |
| fig13 | Week 12 failure modes by condition |
| fig14 | Tokens per stage and model |
