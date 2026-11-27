"""Week 5: score the Week 3 generations with the automatic signals chosen in week4_metrics_rubric.md §3.

    python evaluate.py          score generations.jsonl -> scores.jsonl + results table (markdown)
    python evaluate.py test     offline self-check

Every signal is computed on the *stem* of each valid item (invalid items are already counted by
`python generate.py stats`). "Gold stems" = the RACE questions for the same passage.

  BLEU-4     corpus-level, multi-reference (each stem vs all gold stems of its passage).
             Weak for QG; kept only so numbers can be compared with published QG work.
  ROUGE-L    F1 of the stem vs each gold stem, best match kept.
  BERTScore  F1 (roberta-large, baseline-rescaled) vs each gold stem, best match kept.
  copy       share of the stem's words that appear, in order, in its single closest passage
             sentence. High = the question was lifted from one sentence.
  QA         a fixed answerer model reads the passage and answers each item (options shuffled).
             We record whether it picks the generator's key. The only signal here that says
             anything about correctness.

A "gold (RACE)" row scores the human-written questions the same way, each gold stem against the
*other* gold stems of its passage. It shows what these numbers look like for questions that are
known to be acceptable, so the model rows have something to be read against.
"""
import json, os, random, re, sys
from collections import defaultdict

from generate import OUT_PATH, call, load_corpus, validate_item

QA_MODEL = "openai/gpt-oss-120b"  # strongest of the four; note it also answers its own questions
QA_PATH = "qa_answers.jsonl"      # cached answerer outputs, resumable like generations.jsonl
SCORES_PATH = "scores.jsonl"      # one row per item, kept for correlating with human ratings (Week 10)
GOLD = "gold (RACE)"
LETTERS = "ABCD"

QA_PROMPT = """Answer each multiple-choice question using only the passage.
Return only JSON: {{"answers": ["A", ...]}} with exactly one letter per question, in order.

Passage:
{passage}

Questions:
{questions}"""


# ---------- text similarity (stdlib; same tokenization as generate.py's copy check) ----------

def tokens(text):
    return re.findall(r"\w+", text.lower())


def lcs(a, b):
    """Length of the longest common subsequence of two token lists (classic DP, one row at a time)."""
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(hyp, ref):
    """ROUGE-L F1 = 2PR/(P+R) with P = lcs/len(hyp), R = lcs/len(ref), which simplifies to
    2*lcs/(len(hyp)+len(ref)). Matches the rouge-score package's default (no stemming)."""
    n = lcs(hyp, ref)
    return 2 * n / (len(hyp) + len(ref)) if n else 0.0


def copy_score(stem, passage):
    """LCS precision of the stem against its closest passage sentence.
    Week 4 proposed ROUGE-L against the whole passage, but that is degenerate: a 400-word passage
    contains almost any short word sequence as a subsequence, so every stem would score near 1.
    One sentence at a time measures what we actually care about: lifting from a single sentence."""
    s = tokens(stem)
    sents = [tokens(x) for x in re.split(r"(?<=[.!?])\s+|\n+", passage)]
    return max((lcs(s, t) / len(s) for t in sents if t), default=0.0) if s else 0.0


# ---------- items ----------

def collect(corpus):
    """Every item to score: valid generated items, then the gold RACE items for the same passages."""
    with open(OUT_PATH, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    items = []
    for r in rows:
        for i, q in enumerate(r["questions"] or []):
            if validate_item(q):
                items.append({"model": r["model"], "condition": r["condition"], "passage_id": r["passage_id"],
                              "idx": i, "question": q["question"], "options": q["options"], "answer": q["answer"],
                              "refs": corpus[r["passage_id"]]["questions"]})
    for pid in sorted({r["passage_id"] for r in rows}):
        rec = corpus[pid]
        gold = rec["questions"]
        for i, (q, o, a) in enumerate(zip(gold, rec["options"], rec["answers"])):
            # Leave-one-out: a gold stem compared with itself would score a perfect 1.
            items.append({"model": GOLD, "condition": "-", "passage_id": pid, "idx": i,
                          "question": q, "options": o, "answer": a, "refs": gold[:i] + gold[i + 1:]})
    return items


# ---------- QA answerability ----------

def shuffled(item):
    """Fixed per-item option order shown to the answerer. Without it, the answerer's own letter
    preferences could line up with the generator's (gpt-oss almost never keys D) and inflate agreement."""
    perm = list(range(4))
    random.Random(f"{item['passage_id']}|{item['model']}|{item['condition']}|{item['idx']}").shuffle(perm)
    return perm


def unshuffle(item, letter):
    """Map the answerer's letter (in shuffled order) back to the letter in the item's original order."""
    return LETTERS[shuffled(item)[LETTERS.index(letter)]]


def qa_message(passage, its):
    blocks = []
    for n, it in enumerate(its, 1):
        opts = "\n".join(f"{LETTERS[j]}. {it['options'][p]}" for j, p in enumerate(shuffled(it)))
        blocks.append(f"{n}. {it['question']}\n{opts}")
    return [{"role": "user", "content": QA_PROMPT.format(passage=passage, questions="\n\n".join(blocks))}]


def run_qa(items, corpus):
    """One call per (passage, model, condition) group, answering all of its items at once (~180 calls
    total, keeps us inside the free tier). Results are cached in QA_PATH, so a rerun after the daily
    token cap continues where it stopped."""
    done = {}
    if os.path.exists(QA_PATH):
        with open(QA_PATH, encoding="utf-8") as f:
            for r in map(json.loads, f):
                done[(r["passage_id"], r["model"], r["condition"])] = r
    groups = defaultdict(list)
    for it in items:
        groups[(it["passage_id"], it["model"], it["condition"])].append(it)
    with open(QA_PATH, "a", encoding="utf-8") as out:
        for key, its in groups.items():
            if key in done:
                continue
            resp = call(QA_MODEL, qa_message(corpus[key[0]]["article"], its), temperature=0)
            content = resp["choices"][0]["message"].get("content") if "choices" in resp else None
            try:
                answers = json.loads(content)["answers"]
            except (TypeError, json.JSONDecodeError, KeyError):
                answers = None
            row = {"passage_id": key[0], "model": key[1], "condition": key[2], "qa_model": QA_MODEL,
                   "idx": [it["idx"] for it in its], "answers": answers, "raw": content,
                   "usage": resp.get("usage"), "error": resp.get("error")}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            done[key] = row
            print(f"QA {key[1]:22} {key[2]:9} {key[0]:16} {answers}")
    for key, its in groups.items():
        r = done[key]
        by_idx = dict(zip(r["idx"], r["answers"] if isinstance(r["answers"], list) else []))
        for it in its:
            a = by_idx.get(it["idx"])
            it["qa_pick"] = unshuffle(it, a) if a in LETTERS else None  # None = answerer gave no usable letter
            it["qa_correct"] = None if it["qa_pick"] is None else it["qa_pick"] == it["answer"]


# ---------- BERTScore ----------

def bertscore_best(items):
    """Best BERTScore F1 of each stem over its references, scored in one batch.
    rescale_with_baseline: raw roberta-large F1 sits in a narrow ~0.85-0.95 band, and the authors'
    rescaling spreads it out without changing the ranking."""
    from bert_score import score  # heavy import (torch); keep it out of `test`
    pairs = [(i, ref) for i, it in enumerate(items) for ref in it["refs"]]
    _, _, f1 = score([items[i]["question"] for i, _ in pairs], [ref for _, ref in pairs],
                     lang="en", rescale_with_baseline=True, batch_size=64)
    best = {}
    for (i, _), f in zip(pairs, f1.tolist()):
        best[i] = max(best.get(i, f), f)
    for i, it in enumerate(items):
        it["bertscore"] = best[i]


# ---------- report ----------

def table(items):
    from nltk.translate.bleu_score import corpus_bleu
    groups = defaultdict(list)
    for it in items:
        groups[(it["model"], it["condition"])].append(it)
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    print("| model | condition | items | BLEU-4 | ROUGE-L | BERTScore F1 | copy | QA agrees with key |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for (model, cond), its in sorted(groups.items(), key=lambda kv: (kv[0][0] == GOLD, kv[0])):
        bleu = corpus_bleu([[tokens(r) for r in it["refs"]] for it in its], [tokens(it["question"]) for it in its])
        answered = [it["qa_correct"] for it in its if it["qa_correct"] is not None]
        print(f"| {model} | {cond} | {len(its)} | {100 * bleu:.1f} | {mean([it['rouge_l'] for it in its]):.2f} | "
              f"{mean([it['bertscore'] for it in its]):.2f} | {mean([it['copy'] for it in its]):.2f} | "
              f"{sum(answered)}/{len(answered)} ({100 * mean(answered):.0f}%) |")


def main():
    corpus = {r["passage_id"]: r for r in load_corpus()}
    items = collect(corpus)
    run_qa(items, corpus)  # first: the only step that can stop early (rate limit)
    for it in items:
        q = tokens(it["question"])
        it["rouge_l"] = max(rouge_l(q, tokens(r)) for r in it["refs"])
        it["copy"] = copy_score(it["question"], corpus[it["passage_id"]]["article"])
    bertscore_best(items)
    with open(SCORES_PATH, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps({k: v for k, v in it.items() if k != "refs"}, ensure_ascii=False) + "\n")
    table(items)


def test():
    assert rouge_l(tokens("the cat sat"), tokens("The cat sat")) == 1.0
    assert rouge_l(tokens("a b c d"), tokens("a x c y")) == 0.5           # lcs 2 -> 2*2/8
    assert rouge_l(tokens("a"), tokens("b")) == 0.0
    assert copy_score("the cat sat", "Dogs bark. The cat sat here.") == 1.0  # closest sentence, not passage
    assert copy_score("why", "Dogs bark.") == 0.0
    it = {"passage_id": "p", "model": "m", "condition": "c", "idx": 0, "options": list("wxyz"), "answer": "B"}
    perm = shuffled(it)
    assert sorted(perm) == [0, 1, 2, 3] and perm == shuffled(it)          # a permutation, and reproducible
    shown_at = perm.index(1)                                               # where the key "x" was shown
    assert unshuffle(it, LETTERS[shown_at]) == "B"
    print("ok")


if __name__ == "__main__":
    {"test": test}.get(sys.argv[1] if len(sys.argv) > 1 else "", main)()
