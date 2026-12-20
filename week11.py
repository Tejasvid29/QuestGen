"""Week 11: open-ended comparison. Same models, same topics, NO passage ("what should a student know about X?").

    python week11.py run       derive a topic per passage, generate 4 unconditioned MCQs per (topic, model)
    python week11.py compare   comparison axes: unconditioned vs the Week 3 zero-shot passage-conditioned set
    python week11.py test      offline self-check

Design (see week11_design.md). The comparison is descriptive, not a horse race: for each axis we report what each condition
produces, not which is "better". Axes and how each is measured (no human labels needed; all cached, resumable):
  1 coverage          share of the passage's sentences touched by at least one item (>= 2 shared content words with stem+key)
  2 cognitive level   Bloom level of each item (Week 7 classifier, blind to condition)
  3 grounding         with the passage and a "none" option, does the answerer pick the key (supported), "none" (source-absent), or another?
  4 hallucination     unconditioned only: the other verifier model(s) (gpt-oss-20b, qwen3.8-27b; never the generator itself) answer closed-book; "disputed" = all of them disagree with the key
  5 difficulty        closed-book accuracy of gpt-oss-20b (how much an item can be answered without the passage); with-passage accuracy = column 3
  6 redundancy        mean pairwise content-word Jaccard of stems within one model's 4 items for a topic (higher = more repetitive)
  7 overlap           mean over unconditioned items of the max Jaccard (stem+key) with the conditioned items of the same passage
"""
import re, sys
from itertools import combinations

import qg
import week7, week9
from generate import N_QUESTIONS, SYSTEM, TEMPERATURE

TOPIC = """Name the topic of the passage below as a short noun phrase (2-6 words) that a textbook chapter or course unit could be titled.
Do not include names of people, places or events that only this passage mentions.
Return only JSON: {{"topic": "..."}}

Passage:
{passage}"""
UNCOND = f"""A teacher is preparing a quiz for grade 9-12 students on the topic below. No reading passage is provided.
Write exactly {N_QUESTIONS} multiple-choice questions on what a student should know about this topic.
Each question must have exactly 4 options and exactly one correct option.
Return only JSON in this format:
{{{{"questions": [{{{{"question": "...", "options": ["...", "...", "...", "..."], "answer": "A"}}}}]}}}}
"answer" is the letter (A, B, C or D) of the correct option.

Topic: """


def topics(c):
    out = {}
    for pid in qg.passage_ids():
        r = qg.ask("week11_topic", pid, qg.STRONG, [{"role": "user", "content": TOPIC.format(passage=c[pid]["article"])}])
        out[pid] = r["topic"].strip() if isinstance(r, dict) and isinstance(r.get("topic"), str) else None
    return out


def run():
    c = qg.corpus()
    tp = topics(c)
    out = []
    for model in qg.GEN_MODELS:
        for pid, t in tp.items():
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": UNCOND + t}]
            out += qg.items_from(qg.ask("week11_gen", f"{pid}|{model}", model, msgs, TEMPERATURE), passage_id=pid, model=model, condition="uncond", topic=t)
    qg.save_items("items_week11", out)
    print(len(out), "valid unconditioned items;", {p[:12]: t for p, t in tp.items()})


def coverage(items, passage):
    sents = [qg.content(s) for s in re.split(r"(?<=[.!?])\s+|\n+", passage) if len(s.split()) >= 8]
    if not sents:
        return float("nan")
    sets = [qg.content(i["question"]) | qg.content(week9.key_text(i)) for i in items]
    return sum(any(len(s & x) >= 2 for x in sets) for s in sents) / len(sents)


def redundancy(items):
    sets = [qg.content(i["question"]) for i in items]
    return qg.mean(qg.jaccard(a, b) for a, b in combinations(sets, 2)) if len(sets) > 1 else None


def overlap(unc, cond):
    """Mean over unconditioned items of the best Jaccard (stem+key content words) against conditioned items of the same passage."""
    sig = lambda i: qg.content(i["question"]) | qg.content(week9.key_text(i))
    return qg.mean(max((qg.jaccard(sig(u), sig(x)) for x in cond if x["passage_id"] == u["passage_id"]), default=0.0) for u in unc)


def compare():
    c = qg.corpus()
    cond = qg.baseline_items(("zero_shot",), qg.GEN_MODELS)
    unc = qg.load_items("items_week11")
    both = week9.checks(cond + unc, c, tag="week11")
    week7.classify(both, c, qg.passage_ids())
    # hallucination: closed-book answers by the two non-generator models, uncond items only
    for pid, g in qg.by_group(unc, "passage_id").items():
        g = sorted(g, key=lambda i: i["id"])
        ans = {m: qg.answer(g, None, m, tag="week11v") for m in qg.VERIFIERS}
        for i in g:
            others = [ans[m][i["id"]] for m in qg.VERIFIERS if m != i["model"]]
            i["disputed"] = bool(others) and all(o is not None and o != i["answer"] for o in others)
    pct = lambda xs: f"{100 * qg.mean(float(x) for x in xs if x is not None):.0f}%"
    print("| model | condition | items | coverage | supported by passage | source-absent | closed-book acc | disputed | redundancy | overlap w/ conditioned |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in qg.GEN_MODELS:
        for name in ("zero_shot", "uncond"):
            g = [i for i in both if i["model"] == m and i["condition"] == name]
            cov = qg.mean(coverage([i for i in g if i["passage_id"] == p], c[p]["article"]) for p in qg.passage_ids())
            red = qg.mean(redundancy([i for i in g if i["passage_id"] == p]) for p in qg.passage_ids())
            ov = overlap(g, [i for i in both if i["condition"] == "zero_shot"]) if name == "uncond" else float("nan")
            print(f"| {qg.short(m)} | {name} | {len(g)} | {cov:.0%} | {pct(i['roundtrip'] for i in g)} | {pct(i['no_correct'] for i in g)} | "
                  f"{pct(i['closed_book'] for i in g)} | {pct(i.get('disputed') for i in g) if name == 'uncond' else '-'} | {red:.2f} | {ov:.2f} |")
    print("\nBloom level distribution (blind classifier), models pooled:")
    for name in ("zero_shot", "uncond"):
        g = [i for i in both if i["condition"] == name and i["produced"]]
        print(f"  {name:<10} " + "  ".join(f"{lv} {qg.mean(i['produced'] == lv for i in g):.0%}" for lv in week7.LEVELS) + f"  (n={len(g)})")
    qg.save_items("scored_week11", both)


def test():
    sents = "The quick brown fox jumped over the lazy sleeping dog today. Nothing else happens in this other sentence at all really."
    it = {"question": "What jumped over the lazy dog?", "options": ["fox", "cat", "cow", "pig"], "answer": "A"}
    assert coverage([it], sents) == 0.5 and coverage([], sents) == 0.0
    assert redundancy([it, it]) == 1.0 and redundancy([it]) is None
    assert overlap([{**it, "passage_id": "p"}], [{**it, "passage_id": "p"}]) == 1.0 and overlap([{**it, "passage_id": "p"}], []) == 0.0
    assert UNCOND.endswith("Topic: ") and '"questions"' in UNCOND
    print("ok")


if __name__ == "__main__":
    {"run": run, "compare": compare, "test": test}[sys.argv[1] if len(sys.argv) > 1 else "test"]()
