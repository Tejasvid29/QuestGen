"""Week 8: distractor generation. Given passage + question + correct answer, write 3 wrong options under one of 4 strategies.

    python week8.py run       generate (6 passages x 3 models x 4 strategies), then check plausibility
    python week8.py report    strategy comparison table
    python week8.py test      offline self-check

Strategies: plain (control: "3 plausible wrong options"), near_miss (semantically close to the answer),
misconception (a mistake a student who misread/misremembered would make), wrong_unit (same kind of thing as the answer
but the wrong value, unit, entity or time). Inputs are the first 2 RACE questions per passage, so the gold distractors
for the same stems are the reference.

Plausibility checks (no human needed; the Week 10 rater can audit them):
  valid       3 distinct options, none equal to or containing the key, none empty.
  format      length within 0.5-2x the key's, and numeric iff the key is numeric (a cue a test-wise student uses).
  collision   with the passage, the answerer (with a "none" option) no longer picks the key -> a distractor is arguably correct.
  closed-book the answerer WITHOUT the passage picks the key less often when distractors are plausible (lower = harder to guess).
  judge       an LLM rates each distractor 1-3 for plausibility, blind to the strategy.
"""
import random, re, sys

import qg

STRATS = {
    "plain": "Write 3 plausible but incorrect options (distractors).",
    "near_miss": "Write 3 distractors that are semantically close to the correct answer: the same category and similar wording, wrong in one specific way.",
    "misconception": "Write 3 distractors that each reflect a mistake a student could make: misreading the passage, mixing up two details, or a common wrong assumption.",
    "wrong_unit": "Write 3 distractors that are the right kind of thing but the wrong value: a wrong number, unit, name, place or time of the same type as the correct answer.",
}
PASSAGES = qg.passage_ids()[:6]
Q_PER_PASSAGE = 2
GEN = """Below is a passage and {n} multiple-choice questions, each with its correct answer. For each question, {strategy}
Each distractor must be wrong according to the passage, similar in length and form to the correct answer, and different from the others.
Return only JSON: {{"distractors": [["d1", "d2", "d3"], ...]}} with one list of 3 per question, in order.

Passage:
{passage}

Questions:
{questions}"""
JUDGE = """Rate every distractor (wrong option) of the multiple-choice questions below for plausibility to a student who has read the passage only once.
3 = tempting: a reasonable student might pick it. 2 = weak: clearly wrong but on topic. 1 = implausible: off-topic, absurd, or obviously wrong from its wording.
Return only JSON: {{"ratings": [[r1, r2, r3], ...]}} with one list of 3 ratings per question, in order, the distractors in the order shown.

Passage:
{passage}

Questions:
{questions}"""


def stem_block(items):
    return "\n\n".join(f"{n}. {it['question']}\nCorrect answer: {it['options'][qg.LETTERS.index(it['answer'])]}" for n, it in enumerate(items, 1))


def make_item(src, model, strat, ds):
    """Rebuild the MCQ: key + 3 distractors, key position fixed by hash of the id so it isn't always A."""
    key = src["options"][qg.LETTERS.index(src["answer"])]
    opts = [key] + ds
    random.Random(f"{src['id']}|{model}|{strat}").shuffle(opts)
    return {"id": f"{src['passage_id']}|{qg.short(model)}|dist_{strat}|{src['idx']}", "passage_id": src["passage_id"], "model": model,
            "condition": f"dist_{strat}", "strategy": strat, "idx": src["idx"], "question": src["question"], "options": opts,
            "answer": qg.LETTERS[opts.index(key)], "distractors": ds}


def check_valid(key, ds):
    ds_n = [d.strip().lower() for d in ds]
    k = key.strip().lower()
    return (len(ds) == 3 and all(isinstance(d, str) and d.strip() for d in ds) and len(set(ds_n)) == 3
            and all(d != k and d not in k and k not in d for d in ds_n))


def is_num(s):
    return bool(re.fullmatch(r"[\d\s.,%$€£:/-]+\w{0,8}", s.strip())) and bool(re.search(r"\d", s))


def format_cue(key, ds):
    """True if a distractor differs from the key in length (outside 0.5-2x) or in being numeric."""
    return any(not 0.5 <= len(d) / max(len(key), 1) <= 2 or is_num(d) != is_num(key) for d in ds)


def run():
    c = qg.corpus()
    gold = [g for g in qg.gold_items(PASSAGES, Q_PER_PASSAGE)]
    items = []
    for strat, text in STRATS.items():
        for model in qg.GEN_MODELS:
            for pid in PASSAGES:
                src = [g for g in gold if g["passage_id"] == pid]
                prompt = GEN.format(n=len(src), strategy=text, passage=c[pid]["article"], questions=stem_block(src))
                r = qg.ask("week8_gen", f"{pid}|{model}|{strat}", model, [{"role": "user", "content": prompt}], 0.7)
                dl = r.get("distractors") if isinstance(r, dict) else None
                for s, ds in zip(src, dl if isinstance(dl, list) and len(dl) == len(src) else []):
                    ok = isinstance(ds, list) and check_valid(s["options"][qg.LETTERS.index(s["answer"])], ds)
                    it = make_item(s, model, strat, ds) if ok else None
                    if it:
                        it["format_cue"] = format_cue(s["options"][qg.LETTERS.index(s["answer"])], ds)
                        items.append(it)
    gold_ref = [{**g, "condition": "dist_gold", "strategy": "gold", "model": qg.GOLD,
                 "distractors": [o for j, o in enumerate(g["options"]) if qg.LETTERS[j] != g["answer"]],
                 "format_cue": format_cue(g["options"][qg.LETTERS.index(g["answer"])], [o for j, o in enumerate(g["options"]) if qg.LETTERS[j] != g["answer"]])}
                for g in gold]
    allitems = items + gold_ref
    for it in gold_ref:
        it["id"] = f"{it['passage_id']}|gold|dist_gold|{it['idx']}"
    probe(allitems, c)
    qg.save_items("items_week8", allitems)
    print(len(items), "valid generated distractor sets of", len(STRATS) * len(qg.GEN_MODELS) * len(gold))


def probe(items, c):
    for strat in list(STRATS) + ["gold"]:
        for pid in PASSAGES:
            g = [i for i in items if i["strategy"] == strat and i["passage_id"] == pid]
            if not g:
                continue
            book = qg.answer(g, c[pid]["article"], none_option=True, tag="week8")
            closed = qg.answer(g, None, qg.WEAK, tag="week8")  # weaker model, no passage
            for i in g:
                i["roundtrip"] = book[i["id"]] == i["answer"]
                i["collision"] = book[i["id"]] not in (None, i["answer"])
                i["closed_book_correct"] = None if closed[i["id"]] is None else closed[i["id"]] == i["answer"]
    for pid in PASSAGES:  # blind plausibility rating: all strategies and gold mixed, one call per passage
        g = sorted((i for i in items if i["passage_id"] == pid and "roundtrip" in i), key=lambda i: i["id"])
        random.Random(pid).shuffle(g)
        qs = "\n\n".join(f"{n}. {i['question']}\nCorrect answer: {i['options'][qg.LETTERS.index(i['answer'])]}\nDistractors: " +
                         " | ".join(i["distractors"]) for n, i in enumerate(g, 1))
        r = qg.ask("week8_judge", f"{pid}|{len(g)}", qg.ANSWERER, [{"role": "user", "content": JUDGE.format(passage=c[pid]["article"], questions=qs)}])
        rt = r.get("ratings") if isinstance(r, dict) else None
        for i, rr in zip(g, rt if isinstance(rt, list) and len(rt) == len(g) else [None] * len(g)):
            ok = isinstance(rr, list) and len(rr) == 3 and all(x in (1, 2, 3) for x in rr)
            i["plausibility"] = qg.mean(rr) if ok else None


def report():
    items = qg.load_items("items_week8")
    pct = lambda xs: f"{100 * qg.mean(float(x) for x in xs if x is not None):.0f}%"
    print("| strategy | model | sets | collision | closed-book acc | format cue | plausibility (1-3) |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for strat in list(STRATS) + ["gold"]:
        for m in (qg.GEN_MODELS if strat != "gold" else [qg.GOLD]):
            g = [i for i in items if i["strategy"] == strat and i["model"] == m and "roundtrip" in i]
            if g:
                print(f"| {strat} | {qg.short(m)} | {len(g)} | {pct(i['collision'] for i in g)} | {pct(i['closed_book_correct'] for i in g)} | "
                      f"{pct(i['format_cue'] for i in g)} | {qg.mean(i.get('plausibility') for i in g):.2f} |")
    print("\nBy strategy, models pooled:")
    for strat in list(STRATS) + ["gold"]:
        g = [i for i in items if i["strategy"] == strat and "roundtrip" in i]
        print(f"  {strat:<14} n={len(g):<3} collision {pct(i['collision'] for i in g):>4}  closed-book {pct(i['closed_book_correct'] for i in g):>4}  "
              f"format cue {pct(i['format_cue'] for i in g):>4}  plausibility {qg.mean(i.get('plausibility') for i in g):.2f}")


def test():
    assert check_valid("Paris", ["Rome", "Berlin", "Madrid"]) and not check_valid("Paris", ["Rome", "Rome", "Madrid"])
    assert not check_valid("Paris", ["Rome", "Berlin", "Paris"]) and not check_valid("the red car", ["red car", "x", "y"])
    assert is_num("1998") and is_num("45%") and is_num("3 km") and not is_num("Paris")
    assert format_cue("1998", ["Paris", "2001", "1990"]) and not format_cue("1998", ["2001", "1990", "1987"])
    assert format_cue("Paris", ["a very very very very very long distractor", "Rome", "Oslo"])
    src = {"id": "p|gold|-|0", "passage_id": "p", "idx": 0, "question": "Q?", "options": ["a", "b", "c", "d"], "answer": "B"}
    it = make_item(src, "m/x", "near_miss", ["x", "y", "z"])
    assert it["options"][qg.LETTERS.index(it["answer"])] == "b" and sorted(it["options"]) == ["b", "x", "y", "z"]
    print("ok")


if __name__ == "__main__":
    {"run": run, "report": report, "test": test}[sys.argv[1] if len(sys.argv) > 1 else "test"]()
