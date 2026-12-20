"""Week 6: chain-of-thought generation. The model first names the key concept and learning objective, then writes the item.

    python week6.py run       generate with the CoT prompt (3 models x 10 passages), cached in runs/week6_cot.jsonl
    python week6.py compare   CoT vs the Week 3 zero-shot baseline on the same passages (+ paired bootstrap CI)
    python week6.py test      offline self-check

The reasoning step is written into the JSON *before* the question (key_concept, learning_objective, question, ...),
so the model commits to the objective first. Same passages, models, temperature and N as the baseline.
"""
import sys
from collections import defaultdict

import qg
from evaluate import copy_score, rouge_l, tokens
from generate import INSTRUCTIONS, N_QUESTIONS, SYSTEM, TEMPERATURE
from week10 import boot_ci

COT = f"""Write exactly {N_QUESTIONS} multiple-choice questions that test comprehension of the passage below.
Work in two steps for each question. Step 1: name the "key_concept" the question is about and state the "learning_objective"
(what a student who answers correctly has shown they can do). Step 2: write a question that tests that objective.
Each question must be answerable from the passage alone, have exactly 4 options, and exactly one correct option.
Return only JSON in this format:
{{"questions": [{{"key_concept": "...", "learning_objective": "...", "question": "...", "options": ["...", "...", "...", "..."], "answer": "A"}}]}}
"answer" is the letter (A, B, C or D) of the correct option.

Passage:
"""
NAME = "week6_cot"


def run():
    c, out = qg.corpus(), []
    for model in qg.GEN_MODELS:
        for pid in qg.passage_ids():
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": COT + c[pid]["article"]}]
            parsed = qg.ask(NAME, f"{pid}|{model}", model, msgs, TEMPERATURE)
            out += qg.items_from(parsed, passage_id=pid, model=model, condition="cot")
    qg.save_items("items_week6", out)
    print(len(out), "valid CoT items;", qg.tokens_used(NAME), "tokens")


def score(items, c):
    """Add qa_correct (round-trip), copy and rouge_l (best match over gold stems) to each item."""
    for (pid, model, cond), its in qg.by_group(items, "passage_id", "model", "condition").items():
        picks = qg.answer(its, c[pid]["article"], tag="week6n")
        for it in its:
            it["qa_correct"] = None if picks[it["id"]] is None else picks[it["id"]] == it["answer"]
            it["copy"] = copy_score(it["question"], c[pid]["article"])
            it["rouge_l"] = max(rouge_l(tokens(it["question"]), tokens(g)) for g in c[pid]["questions"])
    return items


def compare():
    c = qg.corpus()
    models = qg.GEN_MODELS
    base = score(qg.baseline_items(("zero_shot",), models), c)
    cot = score(qg.load_items("items_week6"), c)
    calls = len(qg.passage_ids()) * len(models) * N_QUESTIONS
    print("| model | condition | valid items | QA agrees | copy | ROUGE-L | distinct concepts/passage |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for m in models:
        for name, its in (("zero_shot", base), ("cot", cot)):
            g = [i for i in its if i["model"] == m]
            qa = [i["qa_correct"] for i in g if i["qa_correct"] is not None]
            concepts = [len({x.get("key_concept", "").lower() for x in g if x["passage_id"] == p}) for p in qg.passage_ids()] if name == "cot" else None
            print(f"| {qg.short(m)} | {name} | {len(g)}/{calls // len(models)} | {sum(qa)}/{len(qa)} ({100 * qg.mean(qa):.0f}%) | "
                  f"{qg.mean(i['copy'] for i in g):.2f} | {qg.mean(i['rouge_l'] for i in g):.2f} | "
                  f"{qg.mean(concepts) if concepts else float('nan'):.1f} |")
    print("\nPaired difference, cot minus zero_shot (all 3 models pooled), 95% CI over passages:")
    rows = [{**i, "q": float(i["qa_correct"])} for i in base + cot if i["qa_correct"] is not None]
    for metric in ("q", "copy", "rouge_l"):
        f = lambda rs, k=metric: qg.mean(r[k] for r in rs if r["condition"] == "cot") - qg.mean(r[k] for r in rs if r["condition"] == "zero_shot")
        lo, hi = boot_ci(rows, f)
        print(f"  {'qa_correct' if metric == 'q' else metric:<10} {f(rows):+.3f}  [{lo:+.3f}, {hi:+.3f}]")
    tok = lambda n: qg.tokens_used(n)
    print(f"\nCoT generation tokens: {tok(NAME)}; zero-shot baseline tokens (same 3 models, 10 passages): "
          f"{sum((r['usage'] or {}).get('total_tokens', 0) for r in map(__import__('json').loads, open('generations.jsonl')) if r['condition'] == 'zero_shot' and r['model'] in models and r['passage_id'] in qg.passage_ids())}")


def test():
    assert "key_concept" in COT and COT.rstrip().endswith("Passage:") and INSTRUCTIONS.rstrip().endswith("Passage:")
    got = qg.items_from({"questions": [{"key_concept": "k", "learning_objective": "l", "question": "Q?", "options": list("abcd"), "answer": "A"}]},
                        passage_id="p", model="m", condition="cot")
    assert got[0]["learning_objective"] == "l"
    print("ok")


if __name__ == "__main__":
    {"run": run, "compare": compare, "test": test}[sys.argv[1] if len(sys.argv) > 1 else "test"]()
