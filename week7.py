"""Week 7: controllable generation by Bloom level. Request a tier, then measure whether the produced level matches.

    python week7.py run       generate 2 items per (passage, model, requested level); classify every item blind
    python week7.py report    level-control accuracy, confusion matrix, per-level recall, classifier agreement
    python week7.py test      offline self-check

Tiers (Anderson & Krathwohl 2001): remember, understand, apply, analyze. Evaluate/create are left out: a passage-based MCQ
with one keyed answer can't really test them. "Produced level" is judged by an LLM that never sees the requested level;
two different classifiers label every item so the measurement's own reliability is reported (no human Bloom labels exist).
Uses the first 6 passages of the Week 10 sample to stay inside the free tier.
"""
import random, sys
from collections import Counter, defaultdict

import qg
from generate import SYSTEM, TEMPERATURE

LEVELS = ["remember", "understand", "apply", "analyze"]
N_PER_CELL = 2
PASSAGES = qg.passage_ids()[:6]
CLASSIFIERS = qg.CLASSIFIERS

DEFS = {
    "remember": "recall a fact stated in the passage (who, what, when, where, which). Verbs: identify, name, list, recall.",
    "understand": "explain ideas in other words: main idea, summary, meaning of a statement, cause or reason given. Verbs: explain, summarize, paraphrase, describe.",
    "apply": "use information from the passage in a new, concrete situation the passage does not describe. Verbs: apply, predict, use, demonstrate.",
    "analyze": "break the passage into parts and relate them: compare, contrast, infer motives or implications, judge how an argument is built. Verbs: compare, infer, distinguish, examine.",
}
DEF_TEXT = "\n".join(f"- {k}: {v}" for k, v in DEFS.items())

GEN = """Write exactly {n} multiple-choice questions about the passage below. Every question must target the Bloom's taxonomy level "{level}":
{definition}
Each question must be answerable from the passage alone (for "apply", the passage must give what is needed to reason about the new situation), have exactly 4 options, and exactly one correct option.
Return only JSON in this format:
{{"questions": [{{"question": "...", "options": ["...", "...", "...", "..."], "answer": "A"}}]}}
"answer" is the letter (A, B, C or D) of the correct option.

Passage:
"""
CLASSIFY = """Below is a passage and numbered multiple-choice questions about it. Label the cognitive level that answering each question requires,
using exactly one of these Bloom's taxonomy levels:
{defs}
Return only JSON: {{"levels": ["remember", ...]}} with one label per question, in order.

Passage:
{passage}

Questions:
{questions}"""


def run():
    c, out = qg.corpus(), []
    for level in LEVELS:
        for model in qg.GEN_MODELS:
            for pid in PASSAGES:
                prompt = GEN.format(n=N_PER_CELL, level=level, definition=DEFS[level]) + c[pid]["article"]
                msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
                parsed = qg.ask("week7_gen", f"{pid}|{model}|{level}", model, msgs, TEMPERATURE)
                out += qg.items_from(parsed, passage_id=pid, model=model, condition=f"bloom_{level}", requested=level)
    # Reference sets classified in the same blind batches: baseline zero-shot and RACE gold for the same passages.
    ref = qg.baseline_items(("zero_shot",), qg.GEN_MODELS, PASSAGES) + qg.gold_items(PASSAGES)
    labelled = classify(out + ref, c)
    qg.save_items("items_week7", [i for i in labelled if i["condition"].startswith("bloom_")])
    qg.save_items("levels_reference", [i for i in labelled if not i["condition"].startswith("bloom_")])
    print(len(out), "valid Bloom items")


def classify(items, c, passages=PASSAGES):
    """Blind to requested level and source. Adds produced_<k> per classifier and `produced` = first classifier's label."""
    for pid in passages:
        its = sorted((i for i in items if i["passage_id"] == pid), key=lambda i: i["id"])
        if not its:
            continue
        random.Random(pid).shuffle(its)
        qs = "\n\n".join(f"{n}. {i['question']}\n" + "\n".join(f"{qg.LETTERS[j]}. {o}" for j, o in enumerate(i["options"])) for n, i in enumerate(its, 1))
        for k, model in enumerate(CLASSIFIERS):
            msg = [{"role": "user", "content": CLASSIFY.format(defs=DEF_TEXT, passage=c[pid]["article"], questions=qs)}]
            r = qg.ask("week7_classify", f"{pid}|{model}|{len(its)}", model, msg)
            labs = r.get("levels") if isinstance(r, dict) else None
            labs = labs if isinstance(labs, list) and len(labs) == len(its) else [None] * len(its)
            for i, lab in zip(its, labs):
                lab = lab.strip().lower() if isinstance(lab, str) else None
                i[f"produced_{k}"] = lab if lab in LEVELS else None
    for i in items:
        i["produced"] = i.get("produced_0")
    return items


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum(a.count(l) * b.count(l) for l in LEVELS) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def report():
    items = qg.load_items("items_week7")
    ref = qg.load_items("levels_reference")
    rows = [i for i in items if i["produced"]]
    print(f"{len(rows)}/{len(items)} generated items labelled\n")
    for k, name in enumerate(["primary (" + qg.short(CLASSIFIERS[0]) + ")", "secondary (" + qg.short(CLASSIFIERS[1]) + ")"]):
        r = [i for i in items if i[f"produced_{k}"]]
        exact = qg.mean(i[f"produced_{k}"] == i["requested"] for i in r)
        adj = qg.mean(abs(LEVELS.index(i[f"produced_{k}"]) - LEVELS.index(i["requested"])) <= 1 for i in r)
        print(f"classifier {name}: level-control accuracy {exact:.0%} exact, {adj:.0%} within one level (chance 25%), n={len(r)}")
    both = [i for i in items if i["produced_0"] and i["produced_1"]]
    print(f"classifier agreement: {qg.mean(i['produced_0'] == i['produced_1'] for i in both):.0%} exact, Cohen's kappa "
          f"{kappa([i['produced_0'] for i in both], [i['produced_1'] for i in both]):.2f}, n={len(both)}\n")

    print("Confusion matrix (primary classifier): rows = requested, columns = produced")
    print("| requested | " + " | ".join(LEVELS) + " | n | recall |\n|---|" + "---:|" * (len(LEVELS) + 2))
    for lv in LEVELS:
        g = [i for i in rows if i["requested"] == lv]
        cnt = Counter(i["produced"] for i in g)
        print(f"| {lv} | " + " | ".join(str(cnt[x]) for x in LEVELS) + f" | {len(g)} | {qg.mean(i['produced'] == lv for i in g):.0%} |")

    print("\nExact accuracy by model:")
    for m in qg.GEN_MODELS:
        g = [i for i in rows if i["model"] == m]
        print(f"  {qg.short(m):<14} {qg.mean(i['produced'] == i['requested'] for i in g):.0%} (n={len(g)})")

    print("\nProduced-level distribution with no level requested (primary classifier):")
    for name, g in (("zero_shot baseline", [i for i in ref if i["condition"] == "zero_shot"]), ("RACE gold", [i for i in ref if i["model"] == qg.GOLD])):
        g = [i for i in g if i["produced"]]
        cnt = Counter(i["produced"] for i in g)
        print(f"  {name:<20} " + "  ".join(f"{x} {cnt[x] / len(g):.0%}" for x in LEVELS) + f"  (n={len(g)})")


def test():
    assert len(LEVELS) == 4 and set(DEFS) == set(LEVELS)
    assert abs(kappa(LEVELS, LEVELS) - 1) < 1e-9 and kappa(["remember"] * 4, ["analyze"] * 4) < 0.01
    assert 'level "apply"' in GEN.format(n=2, level="apply", definition="d")
    print("ok")


if __name__ == "__main__":
    {"run": run, "report": report, "test": test}[sys.argv[1] if len(sys.argv) > 1 else "test"]()
