"""Shared helpers for Weeks 6-13. Reuses generate.py (API call, item validation) and week10.py (bootstrap).

Everything runs on the 10 passages of the Week 10 sample (keeps the free-tier budget small and lets Week 9
judge scores join the human-rated items). Every LLM call goes through `ask`, which caches in a JSONL file,
so any script can be killed and rerun without repeating calls.
"""
import csv, json, os, random, re, sys
from collections import defaultdict

from generate import call, load_corpus, validate_item

GEN_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]  # allam-2-7b dropped: 4k context, 47% QA agreement in Week 5
STRONG = "openai/gpt-oss-120b"
# Roles for the Week 6-13 checks. Answering/closed-book run on the smaller models; all three generators judge and verify,
# so self-preference can be measured for each. Change these lists to use other models (e.g. the lab server's).
ANSWERER = "qwen/qwen3.8-27b"        # reads the passage and answers (round-trip check), rates relevance
WEAK = "openai/gpt-oss-20b"          # closed-book "can it be guessed" answerer
VERIFIERS = GEN_MODELS
CLASSIFIERS = ["qwen/qwen3.8-27b", "openai/gpt-oss-120b"]
JUDGES = GEN_MODELS
GOLD = "gold (RACE)"
LETTERS = "ABCD"
RUNS = "runs"
STOP = set("a an the of to in on at for and or but is are was were be been being it its this that these those with as by from "
           "what which who whom whose when where why how does do did not no than then so such into about over after before "
           "can could would should will may might has have had he she they his her their them you your we our i".split())


def short(model):
    return model.split("/")[-1]


def passage_ids():
    return list(dict.fromkeys(r["passage_id"] for r in csv.DictReader(open("week10/key.csv", encoding="utf-8"))))


def corpus():
    return {r["passage_id"]: r for r in load_corpus()}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def content(text):
    """Content-word set: lowercase alphanumerics minus a small stopword list."""
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


# ---------- cached LLM calls ----------

_cache = {}


def ask(name, key, model, messages, temperature=0.0):
    """Chat call cached in runs/<name>.jsonl under `key`. Returns the parsed JSON object, or None if the reply isn't JSON."""
    path = f"{RUNS}/{name}.jsonl"
    if path not in _cache:
        os.makedirs(RUNS, exist_ok=True)
        _cache[path] = {}
        if os.path.exists(path):
            for line in open(path, encoding="utf-8"):
                r = json.loads(line)
                _cache[path][r["key"]] = r
    c = _cache[path]
    if key not in c:
        resp = call(model, messages, temperature)
        msg = resp["choices"][0]["message"] if "choices" in resp else {}
        c[key] = {"key": key, "model": model, "content": msg.get("content"), "usage": resp.get("usage"), "error": resp.get("error")}
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(c[key], ensure_ascii=False) + "\n")
        print(f"[{name}] {short(model)} {key[:70]}")
    try:
        return json.loads(c[key]["content"])
    except (TypeError, json.JSONDecodeError):
        return None


def tokens_used(name):
    path = f"{RUNS}/{name}.jsonl"
    return sum((json.loads(l).get("usage") or {}).get("total_tokens", 0) for l in open(path)) if os.path.exists(path) else 0


# ---------- items ----------
# An item: {id, passage_id, model, condition, idx, question, options[4], answer, ...extras}

LETTER_PREFIX = re.compile(r"^\(?[A-D][.):]\s+")


def strip_letters(opts):
    """Some models write options as "A. text"; drop the prefix when all four have it (the shuffled prompts add their own)."""
    if isinstance(opts, list) and len(opts) == 4 and all(isinstance(o, str) and LETTER_PREFIX.match(o) for o in opts):
        return [LETTER_PREFIX.sub("", o, count=1) for o in opts]
    return opts


def items_from(parsed, **meta):
    """Valid MCQs from a parsed {"questions": [...]} reply; anything failing generate.validate_item is dropped."""
    qs = parsed.get("questions") if isinstance(parsed, dict) else None
    out = []
    for i, q in enumerate(qs if isinstance(qs, list) else []):
        if isinstance(q, dict):
            q = {**q, "options": strip_letters(q.get("options"))}
        if isinstance(q, dict) and validate_item(q):
            it = {**meta, "idx": i, "question": q["question"].strip(), "options": q["options"], "answer": q["answer"],
                  **{k: v for k, v in q.items() if k not in ("question", "options", "answer")}}
            it["id"] = f"{it['passage_id']}|{short(it['model'])}|{it['condition']}|{i}"
            out.append(it)
    return out


def save_items(name, items):
    with open(f"{RUNS}/{name}.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(it, ensure_ascii=False) + "\n" for it in items)


def load_items(name):
    path = f"{RUNS}/{name}.jsonl"
    return [json.loads(l) for l in open(path, encoding="utf-8")] if os.path.exists(path) else []


def baseline_items(conditions=("zero_shot", "few_shot"), models=None, passages=None):
    """Week 3 generations (valid items only) for the sample passages."""
    keep = set(passages or passage_ids())
    out = []
    for r in map(json.loads, open("generations.jsonl", encoding="utf-8")):
        if r["passage_id"] in keep and r["condition"] in conditions and (models is None or r["model"] in models):
            out += items_from({"questions": r["questions"]}, passage_id=r["passage_id"], model=r["model"], condition=r["condition"])
    return out


def gold_items(passages=None, per_passage=4):
    out, c = [], corpus()
    for pid in passages or passage_ids():
        rec = c[pid]
        for i, (q, o, a) in enumerate(list(zip(rec["questions"], rec["options"], rec["answers"]))[:per_passage]):
            out.append({"id": f"{pid}|gold|-|{i}", "passage_id": pid, "model": GOLD, "condition": "-", "idx": i,
                        "question": q, "options": o, "answer": a})
    return out


# ---------- answerer ----------

QA_OPEN = """Answer each multiple-choice question using only the passage.{none}
Return only JSON: {{"answers": ["A", ...]}} with exactly one letter per question, in order.

Passage:
{passage}

Questions:
{questions}"""
QA_CLOSED = """Answer each multiple-choice question using your own knowledge. No passage is given; if you are unsure, give your best guess.
Return only JSON: {{"answers": ["A", ...]}} with exactly one letter per question, in order.

Questions:
{questions}"""
NONE_RULE = " If no option is supported by the passage, answer E."


def perm(item):
    p = list(range(4))
    random.Random(item["id"]).shuffle(p)  # fixed per item, so reruns show the same order
    return p


def answer(its, passage=None, model=ANSWERER, none_option=False, tag=""):
    """Have `model` answer a batch of items (options shuffled). passage=None -> closed book.
    Returns {item id: letter in the item's own order | 'E' (none option chosen) | None (no usable answer)}."""
    its = list(its)
    blocks = []
    for n, it in enumerate(its, 1):
        opts = [f"{LETTERS[j]}. {it['options'][p]}" for j, p in enumerate(perm(it))]
        if none_option:
            opts.append("E. None of the options is supported by the passage")
        blocks.append(f"{n}. {it['question']}\n" + "\n".join(opts))
    qs = "\n\n".join(blocks)
    prompt = (QA_OPEN.format(passage=passage, questions=qs, none=NONE_RULE if none_option else "") if passage
              else QA_CLOSED.format(questions=qs))
    key = f"{tag}|{short(model)}|{'book' if passage else 'closed'}|{int(none_option)}|" + ",".join(it["id"] for it in its)
    r = ask("answers", key, model, [{"role": "user", "content": prompt}])
    ans = r.get("answers") if isinstance(r, dict) else None
    ans = ans if isinstance(ans, list) and len(ans) == len(its) else [None] * len(its)
    out = {}
    for it, a in zip(its, ans):
        a = a.strip().upper()[:1] if isinstance(a, str) else None
        out[it["id"]] = LETTERS[perm(it)[LETTERS.index(a)]] if a in list(LETTERS) else ("E" if a == "E" and none_option else None)
    return out


def by_group(items, *fields):
    g = defaultdict(list)
    for it in items:
        g[tuple(it[f] for f in fields)].append(it)
    return g


def test():
    assert content("What is the capital of France?") == {"capital", "france"}
    assert jaccard({"a", "b"}, {"b", "c"}) == 1 / 3
    ok = {"question": "Q?", "options": list("wxyz"), "answer": "B", "key_concept": "k"}
    got = items_from({"questions": [ok, {"question": "bad"}, "junk"]}, passage_id="p", model="m/x", condition="c")
    assert len(got) == 1 and got[0]["id"] == "p|x|c|0" and got[0]["key_concept"] == "k"
    it = {"id": "p|x|c|0"}
    assert sorted(perm(it)) == [0, 1, 2, 3] and perm(it) == perm(it)
    assert strip_letters(["A. x", "B. y", "C. z", "D. w"]) == list("xyzw") and strip_letters(["A. x", "y", "z", "w"])[0] == "A. x"
    assert len(passage_ids()) == 10 and None not in list(LETTERS) and "" not in list(LETTERS)
    print("ok")


def check():
    """Deployment check: corpus, sample files, endpoint, and one tiny call per model used in any role."""
    import generate
    print("endpoint:", generate.API_URL)
    for f in ("seed_corpus.json1", "week10/key.csv", "generations.jsonl"):
        print(f"{f:20}", "ok" if os.path.exists(f) else "MISSING (see README setup)")
    for m in sorted({*GEN_MODELS, ANSWERER, WEAK, *VERIFIERS, *CLASSIFIERS, *JUDGES}):
        r = generate.call(m, [{"role": "user", "content": 'Return JSON {"ok": true}'}])
        print(f"{short(m):18}", "ok" if "choices" in r else "FAILED: " + str(r.get("error"))[:150])


if __name__ == "__main__":
    check() if sys.argv[1:] == ["check"] else test()
