"""Week 12: where do the two conditions differ, and how do items fail? Failure-mode taxonomy, frequency per model per condition.

    python week12.py run      score every item for the six failure modes (cached, resumable) -> runs/scored_week12.jsonl
    python week12.py report   taxonomy table, examples, and the conditioned-vs-unconditioned differences
    python week12.py test     offline self-check

Pool: zero-shot (Week 3), CoT (Week 6) and unconditioned (Week 11) items from the 3 generator models on the 10 passages.
Failure modes (an item can have several; all are model-assisted proxies, not human labels, and the Week 10 rater audits a sample):

  unanswerable      conditioned: a QA model reading the passage, offered a "none" option, says no option is supported
  factually wrong   conditioned: QA model picks a different option than the key (key contradicted or ambiguous)
                    unconditioned: the other verifier model(s), closed-book, all disagree with the key (verifiers: gpt-oss-20b and qwen3.8-27b)
  answer leakage    the key's words are in the stem (week9.leakage)
  trivially guessable  the key is the longest option by 1.5x (week9.length_cue), or two weaker models pick it WITHOUT the passage
                    (conditioned only: an unconditioned item is supposed to be answerable from knowledge)
  off-objective     a judge rates the item 1 ("not about an important point") against its target: the passage, or the topic
  source-absent     unconditioned: with the passage and a "none" option, the answerer says nothing supported (concept not in the passage)
"""
import sys
from collections import Counter

import qg
import week9
from week11 import UNCOND

MODES = ["unanswerable", "factually_wrong", "answer_leakage", "trivially_guessable", "off_objective", "source_absent"]
CONDS = ["zero_shot", "cot", "uncond"]
OBJ = """Rate how well each multiple-choice question tests an important point of {target}.
3 = central to it. 2 = a peripheral detail. 1 = not really about it, or about something it does not cover.
Return only JSON: {{"ratings": [3, ...]}} with one rating per question, in order.

{context}

Questions:
{questions}"""


def pool():
    return (qg.baseline_items(("zero_shot",), qg.GEN_MODELS) + qg.load_items("items_week6") + qg.load_items("items_week11"))


def flags(it):
    """Map raw check results to failure modes. None = the check gave no usable answer; n/a modes are False."""
    unc = it["condition"] == "uncond"
    return {
        "unanswerable": not unc and bool(it["no_correct"]),
        "factually_wrong": bool(it.get("disputed")) if unc else it["roundtrip"] is False and not it["no_correct"],
        "answer_leakage": it["leakage"],
        "trivially_guessable": it["length_cue"] or (not unc and bool(it.get("closed_both"))),
        "off_objective": it.get("objective") == 1,
        "source_absent": unc and bool(it["no_correct"]),
    }


def run():
    c = qg.corpus()
    items = week9.checks(pool(), c, tag="week12")
    for pid, g in qg.by_group(items, "passage_id").items():
        pid, g = pid[0], sorted(g, key=lambda i: i["id"])
        closed = {m: qg.answer(g, None, m, tag="week12v") for m in qg.VERIFIERS}
        weak = qg.VERIFIERS  # both smaller models
        for i in g:
            i["closed_both"] = all(closed[m][i["id"]] == i["answer"] for m in weak)
            others = [closed[m][i["id"]] for m in qg.VERIFIERS if m != i["model"]]
            i["disputed"] = bool(others) and all(o is not None and o != i["answer"] for o in others)
        for unc in (False, True):
            sub = [i for i in g if (i["condition"] == "uncond") == unc]
            target, context = (f"the topic \"{sub[0]['topic']}\" (no passage was given to the question writer)", f"Topic: {sub[0]['topic']}") if unc else \
                              ("the passage", f"Passage:\n{c[pid]['article']}")
            qs = "\n\n".join(f"{n}. {i['question']}\n" + "\n".join(f"{qg.LETTERS[j]}. {o}" for j, o in enumerate(i["options"])) for n, i in enumerate(sub, 1))
            r = qg.ask("week12_objective", f"{pid}|{int(unc)}|{len(sub)}", qg.ANSWERER,
                       [{"role": "user", "content": OBJ.format(target=target, context=context, questions=qs)}])
            rt = r.get("ratings") if isinstance(r, dict) else None
            for i, x in zip(sub, rt if isinstance(rt, list) and len(rt) == len(sub) else [None] * len(sub)):
                i["objective"] = x if x in (1, 2, 3) else None
    for i in items:
        i["failures"] = [k for k, v in flags(i).items() if v]
    qg.save_items("scored_week12", items)
    print(len(items), "items scored")


def report():
    items = qg.load_items("scored_week12")
    print("Share of items with each failure mode (n/a = mode not defined for the condition)\n")
    print("| model | condition | items | " + " | ".join(m.replace("_", " ") for m in MODES) + " | any |")
    print("|---|---|---:|" + "---:|" * (len(MODES) + 1))
    na = {"zero_shot": {"source_absent"}, "cot": {"source_absent"}, "uncond": {"unanswerable"}}
    for m in qg.GEN_MODELS:
        for cond in CONDS:
            g = [i for i in items if i["model"] == m and i["condition"] == cond]
            cells = ["n/a" if k in na[cond] else f"{sum(k in i['failures'] for i in g)} ({100 * qg.mean(k in i['failures'] for i in g):.0f}%)" for k in MODES]
            print(f"| {qg.short(m)} | {cond} | {len(g)} | " + " | ".join(cells) + f" | {100 * qg.mean(bool(i['failures']) for i in g):.0f}% |")
    print("\nPooled over models:")
    for cond in CONDS:
        g = [i for i in items if i["condition"] == cond]
        cnt = Counter(k for i in g for k in i["failures"])
        print(f"  {cond:<10} n={len(g):<4} " + "  ".join(f"{k}={cnt[k]}" for k in MODES) + f"  clean={sum(not i['failures'] for i in g)}")

    print("\nExamples")
    for title, sel in (
        ("unconditioned, source-absent but NOT disputed (valid content the passage never mentions)", lambda i: i["condition"] == "uncond" and "source_absent" in i["failures"] and "factually_wrong" not in i["failures"]),
        ("unconditioned, disputed by both other models (possible invented fact or ambiguous key)", lambda i: i["condition"] == "uncond" and "factually_wrong" in i["failures"]),
        ("conditioned, unanswerable or key contradicted by the passage", lambda i: i["condition"] != "uncond" and {"unanswerable", "factually_wrong"} & set(i["failures"])),
        ("conditioned, trivially guessable without the passage", lambda i: i["condition"] != "uncond" and "trivially_guessable" in i["failures"]),
    ):
        hits = [i for i in items if sel(i)]
        print(f"\n- {title}: {len(hits)} items")
        for i in hits[:2]:
            print(f"    [{qg.short(i['model'])}/{i['condition']}] {i['question']}  -> key: {week9.key_text(i)}")
    print("\nMedian relevance rating (3 = central):", {c: sorted(i["objective"] for i in items if i["condition"] == c and i["objective"])[len([1 for i in items if i["condition"] == c and i["objective"]]) // 2] for c in CONDS})


def test():
    base = {"condition": "zero_shot", "no_correct": False, "roundtrip": True, "leakage": False, "length_cue": False, "closed_both": False}
    assert not any(flags(base).values())
    assert flags({**base, "no_correct": True, "roundtrip": False})["unanswerable"] and not flags({**base, "no_correct": True, "roundtrip": False})["factually_wrong"]
    assert flags({**base, "roundtrip": False})["factually_wrong"]
    u = {**base, "condition": "uncond", "no_correct": True, "disputed": True, "closed_both": True}
    f = flags(u)
    assert f["source_absent"] and f["factually_wrong"] and not f["unanswerable"] and not f["trivially_guessable"]
    assert flags({**base, "objective": 1})["off_objective"] and not flags({**base, "objective": 2})["off_objective"]
    assert UNCOND and len(MODES) == 6
    print("ok")


if __name__ == "__main__":
    {"run": run, "report": report, "test": test}[sys.argv[1] if len(sys.argv) > 1 else "test"]()
