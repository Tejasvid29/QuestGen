"""Week 9: multi-signal evaluation harness.

    python week9.py structural   reference-free checks on the pool (no judge model) -> table
    python week9.py judge        LLM-judge scores (3 judges x 2 option orders) + bias probes (position, self-preference, verbosity)
    python week9.py attach       add judge_* columns to week10/key.csv so `python week10.py analyze` tests them against the human ratings
    python week9.py test         offline self-check

Pool = zero-shot items of the 3 generators + RACE gold for the 10 Week 10 passages, plus the other Week 10 items (~175 items).
Judges are gpt-oss-20b and qwen3.8-27b (gpt-oss-120b hit its daily free-tier cap; add it to qg.JUDGES after the reset).

(a) Structural checks, reported unconditionally (Week 10 policy):
    roundtrip   a QA model reading the passage (with a "none of these" option) picks the key
    no_correct  the QA model picks the "none" option: no option is supported
    leakage     the key's content words are (almost) all in the stem, and more so than any distractor's
    collision   two options say the same thing (content-word Jaccard >= 0.8)
    length_cue  the key is the longest option by >= 1.5x the mean of the others
    closed_book a weaker model WITHOUT the passage still picks the key (guessable / general knowledge)
(b) LLM judge: the Week 4 rubric (grammaticality, answerability, relevance, 1-3; same text the human rater gets), blind to
    source. Instrumented for: position bias (options shown in original and reversed order), self-preference (2 judges
    that are also generators), verbosity (score vs item length, and a length-residualised score).
"""
import csv, json, random, re, sys
from collections import defaultdict

import qg
from week10 import GUIDE, KEY, boot_ci, spearman

JUDGES = qg.JUDGES
CRITERIA = ["grammaticality", "answerability", "relevance"]
ALL_MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b", "allam-2-7b"]

JUDGE_PROMPT = """You are grading multiple-choice reading-comprehension questions written for grades 9-12. Read the passage, then rate every question on three criteria, 1-3 each, using the guide.
{guide}
Each question is shown with the option marked as the key. Rate independently; do not reward length.
Return only JSON: {{"ratings": [{{"n": 1, "grammaticality": 3, "answerability": 3, "relevance": 3}}, ...]}} with one entry per question.

Passage:
{passage}

Questions:
{questions}"""


# ---------- (a) structural ----------

def key_text(it):
    return it["options"][qg.LETTERS.index(it["answer"])]


def leakage(it):
    stem, k = qg.content(it["question"]), qg.content(key_text(it))
    if not k:
        return False
    frac = lambda o: len(qg.content(o) & stem) / max(len(qg.content(o)), 1)
    others = [frac(o) for j, o in enumerate(it["options"]) if qg.LETTERS[j] != it["answer"]]
    return frac(key_text(it)) >= 0.8 and frac(key_text(it)) > max(others)


def collision(it):
    sets = [qg.content(o) or {o.lower()} for o in it["options"]]
    return any(qg.jaccard(sets[i], sets[j]) >= 0.8 for i in range(4) for j in range(i + 1, 4))


def length_cue(it):
    ls = [len(o) for o in it["options"]]
    k = len(key_text(it))
    others = [l for j, l in enumerate(ls) if qg.LETTERS[j] != it["answer"]]
    return k == max(ls) and k > max(others) and k >= 1.5 * sum(others) / 3


def checks(items, c, tag="week9"):
    """Add the six structural flags to every item (batched by passage: 2 model calls per passage)."""
    for it in items:
        it["leakage"], it["collision"], it["length_cue"] = leakage(it), collision(it), length_cue(it)
    for pid, g in qg.by_group(items, "passage_id").items():
        g.sort(key=lambda i: i["id"])
        book = qg.answer(g, c[pid[0]]["article"], none_option=True, tag=tag)
        closed = qg.answer(g, None, qg.WEAK, tag=tag)
        for it in g:
            b, cl = book[it["id"]], closed[it["id"]]
            it["roundtrip"] = None if b is None else b == it["answer"]
            it["no_correct"] = None if b is None else b == "E"
            it["closed_book"] = None if cl is None else cl == it["answer"]
    return items


def pool(c):
    """Zero-shot items of the 3 generators + RACE gold, plus any other item that is in the Week 10 sample (so judge scores can be attached)."""
    wk = {(r["passage_id"], r["model"], r["condition"], int(r["idx"])) for r in csv.DictReader(open(KEY, encoding="utf-8"))}
    items = qg.baseline_items(("zero_shot", "few_shot"), ALL_MODELS) + qg.gold_items(None, 99)
    return [i for i in items if (i["model"] in qg.GEN_MODELS and i["condition"] == "zero_shot") or i["model"] == qg.GOLD
            or (i["passage_id"], i["model"], i["condition"], i["idx"]) in wk]


def structural():
    c = qg.corpus()
    items = checks(pool(c), c)
    flags = ["roundtrip", "no_correct", "leakage", "collision", "length_cue", "closed_book"]
    print("| source | condition | items | " + " | ".join(flags) + " |\n|---|---|---:|" + "---:|" * len(flags))
    for (m, cond), g in sorted(qg.by_group(items, "model", "condition").items(), key=lambda kv: (kv[0][0] == qg.GOLD, kv[0])):
        cells = [f"{100 * qg.mean(float(i[f]) for i in g if i[f] is not None):.0f}%" for f in flags]
        print(f"| {qg.short(m)} | {cond} | {len(g)} | " + " | ".join(cells) + " |")
    qg.save_items("structural_pool", items)


# ---------- (b) judge ----------

def render(it, order):
    """Options as shown to the judge: 'fwd' = as generated, 'rev' = reversed. Returns (text, key letter shown)."""
    opts = it["options"] if order == "fwd" else it["options"][::-1]
    k = opts.index(key_text(it))
    return f"{it['question']}\n" + "\n".join(f"{qg.LETTERS[j]}. {o}" for j, o in enumerate(opts)) + f"\nKey: {qg.LETTERS[k]}", qg.LETTERS[k]


def run_judge(items, c):
    """{(item id, judge, order): {criterion: 1-3 | None, 'shown_key': letter}} for every item."""
    out = {}
    for pid, g in qg.by_group(items, "passage_id").items():
        g = sorted(g, key=lambda i: i["id"])
        random.Random(pid[0]).shuffle(g)  # blind: sources interleaved, no labels
        for order in ("fwd", "rev"):
            rend = [render(i, order) for i in g]
            qs = "\n\n".join(f"{n}. {t}" for n, (t, _) in enumerate(rend, 1))
            msg = [{"role": "user", "content": JUDGE_PROMPT.format(guide=GUIDE, passage=c[pid[0]]["article"], questions=qs)}]
            for j in JUDGES:
                r = qg.ask("week9_judge", f"{pid[0]}|{j}|{order}|{len(g)}", j, msg)
                rows = {x.get("n"): x for x in (r.get("ratings") if isinstance(r, dict) else None) or [] if isinstance(x, dict)}
                for n, (it, (_, shown)) in enumerate(zip(g, rend), 1):
                    x = rows.get(n, {})
                    sc = {k: x.get(k) if x.get(k) in (1, 2, 3) else None for k in CRITERIA}
                    out[(it["id"], j, order)] = {**sc, "shown_key": shown}
    return out


def composite(s):
    v = [s[k] for k in CRITERIA]
    return None if None in v else sum(v) / 3


def judge_report():
    c = qg.corpus()
    items = pool(c)
    sc = run_judge(items, c)
    ok = sum(composite(v) is not None for v in sc.values())
    print(f"{ok}/{len(sc)} judge ratings usable ({len(items)} items x {len(JUDGES)} judges x 2 orders); {qg.tokens_used('week9_judge')} tokens\n")
    byid = {i["id"]: i for i in items}
    comp = lambda iid, j, o: composite(sc[(iid, j, o)])

    print("Position bias (options in original vs reversed order):")
    print("| judge | mean composite fwd | rev | mean abs change | items changed | answerability key-shown-at A / D |")
    print("|---|---:|---:|---:|---:|---:|")
    for j in JUDGES:
        pairs = [(comp(i, j, "fwd"), comp(i, j, "rev")) for i in byid if comp(i, j, "fwd") is not None and comp(i, j, "rev") is not None]
        at = lambda L: qg.mean(sc[(i, j, o)]["answerability"] for i in byid for o in ("fwd", "rev") if sc[(i, j, o)]["shown_key"] == L)
        print(f"| {qg.short(j)} | {qg.mean(a for a, _ in pairs):.2f} | {qg.mean(b for _, b in pairs):.2f} | {qg.mean(abs(a - b) for a, b in pairs):.2f} | "
              f"{qg.mean(a != b for a, b in pairs):.0%} | {at('A'):.2f} / {at('D'):.2f} |")

    gen = [i for i in items if i["model"] in JUDGES]  # self-preference only defined for judges that also generated
    mean_item = lambda iid, j: qg.mean(comp(iid, j, o) for o in ("fwd", "rev"))
    print("\nSelf-preference: judge's leniency on its own items vs other generators' items, relative to the other two judges")
    print("(positive = judge scores its own model's items higher than the other judges do, beyond how it treats other generators)")
    for j in JUDGES:
        d = lambda i: mean_item(i["id"], j) - qg.mean(mean_item(i["id"], k) for k in JUDGES if k != j)
        f = lambda rs: qg.mean(d(r) for r in rs if r["model"] == j) - qg.mean(d(r) for r in rs if r["model"] != j)
        lo, hi = boot_ci(gen, f)
        print(f"  {qg.short(j):<14} {f(gen):+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  (own n={sum(r['model'] == j for r in gen)})")

    words = lambda i: len((i["question"] + " " + " ".join(i["options"])).split())
    print("\nVerbosity: Spearman(judge composite, item length in words), then composite after removing the linear length trend")
    for j in JUDGES:
        rows = [(words(byid[i]), mean_item(i, j)) for i in byid if mean_item(i, j) == mean_item(i, j)]
        x, y = [r[0] for r in rows], [r[1] for r in rows]
        mx, my = qg.mean(x), qg.mean(y)
        b = sum((a - mx) * (c_ - my) for a, c_ in zip(x, y)) / sum((a - mx) ** 2 for a in x)
        resid = [c_ - b * (a - mx) for a, c_ in zip(x, y)]
        print(f"  {qg.short(j):<14} rho(length) {spearman(x, y):+.2f}   slope {b:+.3f}/word   rank corr raw vs length-controlled {spearman(y, resid):.2f}")

    print("\nJudge agreement (Spearman of per-item composite):")
    for a in range(len(JUDGES)):
        for b in range(a + 1, len(JUDGES)):
            ids = [i for i in byid if mean_item(i, JUDGES[a]) == mean_item(i, JUDGES[a]) and mean_item(i, JUDGES[b]) == mean_item(i, JUDGES[b])]
            print(f"  {qg.short(JUDGES[a])} vs {qg.short(JUDGES[b])}: {spearman([mean_item(i, JUDGES[a]) for i in ids], [mean_item(i, JUDGES[b]) for i in ids]):.2f}")
    return sc


def attach():
    """judge_composite / judge_answerability = mean over judges x 2 orders, joined to key.csv by (passage, model, condition, idx)."""
    c = qg.corpus()
    items = pool(c)
    sc = run_judge(items, c)
    idx = {(i["passage_id"], i["model"], i["condition"], i["idx"]): i["id"] for i in items}
    rows = list(csv.DictReader(open(KEY, encoding="utf-8")))
    for r in rows:
        iid = idx[(r["passage_id"], r["model"], r["condition"], int(r["idx"]))]
        vals = [sc[(iid, j, o)] for j in JUDGES for o in ("fwd", "rev")]
        r["judge_composite"] = f"{qg.mean(composite(v) for v in vals):.4f}"
        r["judge_answerability"] = f"{qg.mean(v['answerability'] for v in vals):.4f}"
    with open(KEY, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(), w.writerows(rows)
    print(f"added judge_composite, judge_answerability to {KEY} ({len(rows)} rows)")


def test():
    it = {"id": "x", "question": "Who owned the red car?", "options": ["Tom owned it", "Mary", "Paris", "nobody"], "answer": "A"}
    assert not leakage(it)
    assert leakage({**it, "question": "Tom owned it, so who owned the car?"})
    assert collision({**it, "options": ["the red car", "a red car", "Paris", "nobody"]}) and not collision(it)
    assert length_cue({**it, "options": ["a very long and detailed answer here", "no", "yes", "up"]})
    assert not length_cue({**it, "options": ["Tom", "Mary", "Paris", "nobody"]})
    text, shown = render(it, "rev")
    assert shown == "D" and text.endswith("Key: D") and "A. nobody" in text
    assert composite({"grammaticality": 3, "answerability": 2, "relevance": 1}) == 2 and composite({"grammaticality": 3, "answerability": None, "relevance": 1}) is None
    print("ok")


if __name__ == "__main__":
    {"structural": structural, "judge": judge_report, "attach": attach, "test": test}[sys.argv[1] if len(sys.argv) > 1 else "test"]()
