"""Week 10: human validation. One rater, 40 items = 10 passages x (2 RACE gold + 2 generated).

    python week10.py sample     build week10/rater_packet.md, ratings.csv + passages.csv (blank), key.csv (hidden)
    python week10.py reveal     after own answers are in: write key_reveal.md + distractors.csv (Week 2 schema step 3-4)
    python week10.py analyze    human ratings vs each automatic signal (Spearman, kappa, by source)
    python week10.py test       offline self-check

The rater sees passages and items in a shuffled order with no source/model labels. key.csv maps each
item_id back to source (gold/generated), model, condition and its Week 5 signals. Do not show it to the rater.
Rules fixed before any rating is collected are in week10_prereg.md.
"""
import csv, json, os, random, re, sys
from collections import Counter, defaultdict

from evaluate import GOLD, LETTERS
from generate import load_corpus

DIR, SEED = "week10", 10
KEY, RATINGS, PACKET = f"{DIR}/key.csv", f"{DIR}/ratings.csv", f"{DIR}/rater_packet.md"
DIST, MINUTES, REVEAL = f"{DIR}/distractors.csv", f"{DIR}/passages.csv", f"{DIR}/key_reveal.md"
ANNOTATOR = "A1"
CRITERIA = ["grammaticality", "answerability", "relevance"]
ITEM_COLS = ["item_id", "annotator_id", "own_answer", "item_codes", *CRITERIA]
SIGNALS = ["rouge_l", "bertscore", "copy", "qa_correct"]
REFERS = re.compile(r"above|both|all of|none of|neither", re.I)  # options that point at other options can't be shuffled


GUIDE = """
## Score guide (1-3 each; a 1 means the matching item code applies, so record that code too)

| Score | Grammaticality (I1) | Answerability (I2, I3, I5; D1) | Relevance (I5 for 1) |
|---|---|---|---|
| **3** | Stem and options are fluent and read only one way | Exactly one option is supported by the passage, and it is the key | Asks about a main idea or an important detail of the passage |
| **2** | Awkward wording, but the meaning is clear | The key is right, but support is indirect and you hesitated | Asks about a peripheral detail (e.g. a date mentioned in passing) |
| **1** | Ungrammatical or ambiguous (I1) | Key wrong or unsupported (I2), two options defensible (I3), or the fact is not in the passage (I5) | Off-passage: the stem asks about something the passage never mentions (I5) |
"""


def sample():
    rng = random.Random(SEED)
    corpus = {r["passage_id"]: r for r in load_corpus()}
    rows = [json.loads(l) for l in open("scores.jsonl", encoding="utf-8")]
    by_pass = defaultdict(lambda: defaultdict(list))  # passage -> cell -> items
    for r in rows:
        by_pass[r["passage_id"]][(r["model"], r["condition"])].append(r)

    # Stratify by grade: 10 passages from the 20 -> 3,3,2,2 across grades 9-12 (extras on random grades).
    grades = defaultdict(list)
    for pid in sorted(by_pass):
        grades[int(corpus[pid]["flesh_kincaid_grade"])].append(pid)
    order = [9, 10, 11, 12]
    rng.shuffle(order)
    pids = [p for g, n in zip(order, [3, 3, 2, 2]) for p in rng.sample(grades[g], n)]
    rng.shuffle(pids)

    # Generated items: 2 per passage from 2 different model/condition cells, least-used cells first,
    # so models and prompt conditions are spread evenly (gold rows are excluded here).
    use, chosen = Counter(), []
    for pid in pids:
        cells = [c for c in by_pass[pid] if c[0] != GOLD]
        cells.sort(key=lambda c: (use[c], rng.random()))
        gen = [rng.choice(by_pass[pid][c]) for c in cells[:2]]
        use.update(c for c in cells[:2])
        gold = rng.sample(by_pass[pid][(GOLD, "-")], 2)
        chosen.append((pid, gold + gen))

    os.makedirs(DIR, exist_ok=True)
    key, packet = [], ["# Item review packet\n",
        "Follow the Week 2 schema (`labeling instructions/Annotation Schema.pdf`). Read a passage once, then for every item "
        "put **your own answer (A-D)** in `ratings.csv` (`own_answer`). Do all 40 before asking for the key. "
        "Then `key_reveal.md` unlocks (distractor labelling was dropped, see week10_prereg.md): label the item (codes I1-I5, empty = acceptable), then the three 1-3 scores below. Time each passage in `passages.csv`. "
        "Never leave a score blank.\n", GUIDE]
    for pn, (pid, items) in enumerate(chosen, 1):
        rng.shuffle(items)
        packet += [f"\n---\n## Passage {pn}\n", corpus[pid]["article"].strip() + "\n"]
        for qn, it in enumerate(items, 1):
            iid, opts, ans = f"P{pn:02d}Q{qn}", it["options"], LETTERS.index(it["answer"])
            perm = list(range(4))
            if not any(REFERS.search(o) for o in opts):
                rng.shuffle(perm)  # hides the generators' lean toward letter A
            shown = [opts[p] for p in perm]
            packet += [f"\n**{iid}.** {it['question']}\n"] + [f"- {LETTERS[j]}. {o}" for j, o in enumerate(shown)]
            key.append({"item_id": iid, "passage_id": pid, "source": "gold" if it["model"] == GOLD else "generated",
                        "model": it["model"], "condition": it["condition"], "idx": it["idx"],
                        "key": LETTERS[perm.index(ans)], **{s: it[s] for s in SIGNALS}})
    with open(PACKET, "w", encoding="utf-8") as f:
        f.write("\n".join(packet) + "\n")
    with open(KEY, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(key[0]))
        w.writeheader(), w.writerows(key)
    with open(RATINGS, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(ITEM_COLS)
        w.writerows([[k["item_id"], ANNOTATOR] + [""] * (len(ITEM_COLS) - 2) for k in key])
    with open(MINUTES, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["passage_id", "annotator_id", "minutes"])
        w.writerows([[f"P{n:02d}", ANNOTATOR, ""] for n in range(1, len(pids) + 1)])
    print(f"wrote {PACKET}, {RATINGS}, {KEY}: {len(key)} items, {len(pids)} passages")
    print("generated cells:", dict(use))


# ---------- statistics (stdlib; n is tiny so no scipy needed) ----------

def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r, i = [0.0] * len(xs), 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1  # average rank for ties
        i = j + 1
    return r


def pearson(a, b):
    n, ma, mb = len(a), sum(a) / len(a), sum(b) / len(b)
    sa, sb = sum((x - ma) ** 2 for x in a), sum((y - mb) ** 2 for y in b)
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb) ** 0.5 if sa and sb else float("nan")


def spearman(a, b):
    return pearson(ranks(a), ranks(b))


def kappa(a, b):
    """Cohen's kappa for two binary label lists."""
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in (0, 1))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def boot_ci(rows, stat, B=2000):
    """95% CI resampling *passages* (4 items each share a passage, so items aren't independent)."""
    rng, groups = random.Random(SEED), defaultdict(list)
    for r in rows:
        groups[r["passage_id"]].append(r)
    keys, out = list(groups), []
    for _ in range(B):
        s = [r for k in (rng.choice(keys) for _ in keys) for r in groups[k]]
        v = stat(s)
        if v == v:
            out.append(v)
    out.sort()
    return (out[int(.025 * len(out))], out[int(.975 * len(out)) - 1]) if len(out) > 20 else (float("nan"),) * 2


def reveal():
    key = list(csv.DictReader(open(KEY, encoding="utf-8")))
    own = {r["item_id"]: r["own_answer"].strip() for r in csv.DictReader(open(RATINGS, encoding="utf-8"))}
    assert all(own[k["item_id"]] in list(LETTERS) for k in key), "fill own_answer (A-D) for every item first"
    with open(REVEAL, "w", encoding="utf-8") as f:
        f.write("# Key\n\n" + "\n".join(f"- {k['item_id']}: **{k['key']}**" for k in key) + "\n")
    with open(DIST, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "annotator_id", "option", "distractor_label", "distractor_codes"])
        w.writerows([[k["item_id"], ANNOTATOR, o, "", ""] for k in key for o in LETTERS if o != k["key"]])
    print(f"wrote {REVEAL}, {DIST}")


def check_rules(items, dists):
    """Week 2 'four rules' on the labels; a violation is a recording error. Returns messages."""
    bad, codes = [], lambda s: [c for c in re.split(r"[,;\s]+", s.strip()) if c]
    d1 = set()
    for r in dists:
        c, ok = codes(r["distractor_codes"]), r["distractor_label"] == "Functional"
        if ok and c: bad.append(f"{r['item_id']}/{r['option']}: Functional but has codes {c}")
        if not ok and not c: bad.append(f"{r['item_id']}/{r['option']}: Not functional but no codes")
        if "D1" in c: d1.add(r["item_id"])
    for r in items:
        if r["item_id"] in d1 and "I3" not in codes(r["item_codes"]):
            bad.append(f"{r['item_id']}: a distractor is D1 so the item must carry I3")
    return bad


def analyze():
    key = {r["item_id"]: r for r in csv.DictReader(open(KEY, encoding="utf-8"))}
    raw = [r for r in csv.DictReader(open(RATINGS, encoding="utf-8")) if all(r[c].strip() for c in CRITERIA)]
    # Distractor labelling was dropped (amendment in week10_prereg.md): without distractors.csv only the item-level checks run.
    dists = [r for r in csv.DictReader(open(DIST, encoding="utf-8")) if r["distractor_label"].strip()] if os.path.exists(DIST) else []
    bad = check_rules(raw, dists)
    print("rule violations:", *(bad or ["none"]), sep="\n  ")
    rows = []
    for r in raw:
        if all(r[c].strip() for c in CRITERIA):
            k = key[r["item_id"]]
            h = {c: int(r[c]) for c in CRITERIA}
            rows.append({**k, **h, "composite": sum(h.values()) / len(CRITERIA), "acceptable": int(not r["item_codes"].strip()),
                         "matches_key": int(r["own_answer"] == k["key"])})
    print(f"\n{len(rows)} rated items\n")
    sigs = SIGNALS + sorted(c for c in key[next(iter(key))] if c.startswith("judge_"))  # Week 9 judge columns, if added
    num = lambda r, s: float(r[s] == "True") if s == "qa_correct" else float(r[s])
    print(f"{'signal':<14}{'vs':<15}{'spearman':>9}  95% CI (passage bootstrap)")
    for s in sigs:
        for h in ("composite", "answerability"):
            f = lambda rs: spearman([num(r, s) for r in rs], [r[h] for r in rs])
            lo, hi = boot_ci(rows, f)
            print(f"{s:<14}{h:<15}{f(rows):>9.2f}  [{lo:.2f}, {hi:.2f}]")
    f = lambda rs: kappa([int(num(r, "qa_correct")) for r in rs], [r["acceptable"] for r in rs])
    lo, hi = boot_ci(rows, f)
    print(f"\nqa_correct vs acceptable (no item codes): Cohen's kappa {f(rows):.2f}  [{lo:.2f}, {hi:.2f}]")
    f = lambda rs: kappa([int(num(r, "qa_correct")) for r in rs], [r["matches_key"] for r in rs])
    lo, hi = boot_ci(rows, f)
    print(f"qa_correct vs human matches_key: Cohen's kappa {f(rows):.2f}  [{lo:.2f}, {hi:.2f}]")
    print("\nmean human score by source:")
    for src in ("gold", "generated"):
        g = [r for r in rows if r["source"] == src]
        if g:
            print(f"  {src:<10} n={len(g):<3}", "  ".join(f"{c} {sum(r[c] for r in g) / len(g):.2f}" for c in CRITERIA),
                  f" acceptable {sum(r['acceptable'] for r in g) / len(g):.0%}  matches_key {sum(r['matches_key'] for r in g) / len(g):.0%}")


def test():
    assert ranks([10, 20, 20, 30]) == [1, 2.5, 2.5, 4]
    assert abs(spearman([1, 2, 3, 4], [1, 2, 3, 4]) - 1) < 1e-9 and abs(spearman([1, 2, 3], [3, 2, 1]) + 1) < 1e-9
    assert kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1 and abs(kappa([1, 0, 1, 0], [1, 1, 0, 0])) < 1e-9
    ok = lambda c, d: check_rules([{"item_id": "x", "item_codes": c}], [{"item_id": "x", "option": "A", "distractor_label":
          "Not functional" if d else "Functional", "distractor_codes": d}])
    assert ok("", "") == [] and ok("", "D2") == [] and ok("I3", "D1") == []
    assert ok("I1", "D1") and ok("", "")  == [] and check_rules([], [{"item_id": "x", "option": "A", "distractor_label": "Not functional", "distractor_codes": ""}])
    print("ok")


if __name__ == "__main__":
    {"sample": sample, "reveal": reveal, "analyze": analyze, "test": test}[sys.argv[1] if len(sys.argv) > 1 else "test"]()
