# Reproducibility

- **Code:** repository root; Weeks 6-13 are `week6.py` ... `week13.py` plus shared helpers in `qg.py`. `./run_weeks6to13.sh` runs them in order.
- **Determinism:** generation uses temperature 0.7 with seed 42 (best effort on the API side); checks and judges use temperature 0. Option shuffles are seeded from the item id. The Week 10 sample uses seed 10.
- **Caching:** every LLM call is cached in `runs/*.jsonl` keyed by stage, passage, model and prompt contents, so reruns and rate-limit restarts skip finished calls. `runs/` is not in git (RACE-derived).
- **Corpus:** `python generate_seed_corpus.py` rebuilds `seed_corpus.json1` (not tracked; RACE license). Upstream dataset changes made the passage count drift (7,042 vs 7,056).
- **Endpoint:** Groq by default (`GROQ_API_KEY`); any OpenAI-compatible server through `QG_API_URL` and `QG_API_KEY`. `python qg.py check` verifies the setup; `python week13.py test` runs all offline self-checks.
- **This report:** `python report/build_report.py` regenerates every CSV and figure in `report/` from the saved outputs and the Week 10 files.
- **Released data:** `dataset/questgen_v0.jsonl` and `.csv` (486 items, no passage text, no RACE gold) and the datasheet.
- **Dates:** Week 3-5 runs 2026-11-09 to 2026-11-27; Weeks 6-13 runs 2026-11-29 and 2026-12-12; human ratings entered by 2026-12-20.
