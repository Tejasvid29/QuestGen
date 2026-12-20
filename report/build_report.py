"""Rebuild report/ tables (CSV) and figures (PNG) from the saved run outputs.

    python report/build_report.py

Reads runs/*.txt (saved reports of week6-12), scores.jsonl (Week 5), generations.jsonl (Week 3) and week10/{ratings,key}.csv.
Needs matplotlib. No API calls. runs/ is git-ignored (RACE-derived caches); rebuild it with ./run_weeks6to13.sh.
"""
import csv, json, os, re, sys
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, ".")
from generate import validate_item
from week10 import CRITERIA, spearman

R = "report"
FIG, RES, HUM, LLM, MOD = (f"{R}/{d}" for d in ("figures", "results", "human_review", "llm_review", "models"))
for d in (FIG, RES, HUM, LLM, MOD):
    os.makedirs(d, exist_ok=True)
C = ["#2a6f97", "#e07a1f", "#4c9f70", "#9b5de5", "#888888"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130})


def tables(path):
    """Markdown tables in a text file -> list of (header, rows)."""
    out, cur = [], []
    for line in open(path, encoding="utf-8"):
        if line.startswith("|"):
            cur.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif cur:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return [(t[0], [r for r in t[2:]]) for t in out]


def save_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header), w.writerows(rows)


def pct(s):
    m = re.search(r"(-?[\d.]+)%", s)
    return float(m.group(1)) if m else float("nan")


def num(s):
    try:
        return float(s)
    except ValueError:
        return float("nan")


def fig(name):
    plt.tight_layout()
    plt.savefig(f"{FIG}/{name}.png")
    plt.close()


# ---------- Week 3: valid items zero- vs few-shot ----------
valid = defaultdict(int)
calls = defaultdict(int)
for r in map(json.loads, open("generations.jsonl", encoding="utf-8")):
    k = (r["model"].split("/")[-1], r["condition"])
    calls[k] += 1
    valid[k] += sum(validate_item(q) for q in (r["questions"] or []) if isinstance(q, dict))
models = sorted({m for m, _ in valid})
rows = [[m, c, calls[(m, c)], valid[(m, c)]] for m in models for c in ("zero_shot", "few_shot")]
save_csv(f"{RES}/week3_valid_items.csv", ["model", "condition", "calls", "valid_items"], rows)
fig_, ax = plt.subplots(figsize=(6, 3.4))
for j, c in enumerate(("zero_shot", "few_shot")):
    ax.bar([i + j * 0.38 for i in range(len(models))], [valid[(m, c)] for m in models], 0.38, label=c, color=C[j])
ax.set_xticks([i + 0.19 for i in range(len(models))], models)
ax.set_ylabel("valid items (max about 80)")
ax.set_title("Week 3: valid items, zero-shot vs 2-shot")
ax.legend()
fig("fig01_week3_valid_items")

# ---------- Week 5: baseline signals from scores.jsonl ----------
g = defaultdict(list)
for r in map(json.loads, open("scores.jsonl", encoding="utf-8")):
    g[(r["model"].split("/")[-1], r["condition"])].append(r)
mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
rows = []
for (m, c), its in sorted(g.items(), key=lambda kv: (kv[0][0].startswith("gold"), kv[0])):
    qa = [i["qa_correct"] for i in its if i["qa_correct"] is not None]
    rows.append([m, c, len(its), round(mean([i["rouge_l"] for i in its]), 3), round(mean([i["bertscore"] for i in its]), 3),
                 round(mean([i["copy"] for i in its]), 3), round(mean(qa) * 100, 1) if qa else ""])
save_csv(f"{RES}/week5_baseline.csv", ["model", "condition", "items", "rouge_l", "bertscore_f1", "copy", "qa_agrees_pct"], rows)
fig_, axs = plt.subplots(1, 2, figsize=(10, 3.8))
lab = [f"{r[0]}\n{r[1]}" for r in rows]
cols = [C[4] if r[0].startswith("gold") else C[0] for r in rows]
axs[0].bar(range(len(rows)), [r[3] for r in rows], color=cols)
axs[0].set_title("ROUGE-L vs gold stems: models and gold overlap")
axs[1].bar(range(len(rows)), [r[6] or 0 for r in rows], color=cols)
axs[1].set_title("QA answerer agrees with key (%)")
for a in axs:
    a.set_xticks(range(len(rows)), lab, rotation=75, fontsize=7)
fig("fig02_week5_baseline")

# ---------- Week 6: CoT ----------
hdr, rows = tables("runs/week6_compare.txt")[0]
save_csv(f"{RES}/week6_cot_vs_zeroshot.csv", hdr, rows)
fig_, axs = plt.subplots(1, 2, figsize=(10, 3.6))
ms = sorted({r[0] for r in rows})
for j, c in enumerate(("zero_shot", "cot")):
    for a, col in zip(axs, (3, 5)):
        vals = [[num(x[col]) if col == 5 else pct(x[col]) for x in rows if x[0] == m and x[1] == c][0] for m in ms]
        a.bar([i + j * 0.38 for i in range(len(ms))], vals, 0.38, label=c, color=C[j])
for a, t in zip(axs, ("QA agrees with key (%)", "ROUGE-L vs gold stems")):
    a.set_xticks([i + 0.19 for i in range(len(ms))], ms)
    a.set_title(t)
axs[0].legend()
fig("fig03_week6_cot")
paired = re.findall(r"^\s+(\w+)\s+([+-][\d.]+)\s+\[([+-][\d.]+), ([+-][\d.]+)\]", open("runs/week6_compare.txt").read(), re.M)
save_csv(f"{RES}/week6_paired_difference.csv", ["metric", "cot_minus_zero_shot", "ci_low", "ci_high"], paired)
fig_, ax = plt.subplots(figsize=(6, 2.8))
for i, (m, d, lo, hi) in enumerate(paired):
    ax.errorbar(float(d), i, xerr=[[float(d) - float(lo)], [float(hi) - float(d)]], fmt="o", color=C[0], capsize=4)
ax.axvline(0, color="k", lw=0.8)
ax.set_yticks(range(len(paired)), [p[0] for p in paired])
ax.set_title("Week 6: CoT minus zero-shot, 95% CI over passages")
fig("fig04_week6_paired_difference")

# ---------- Week 7: Bloom control ----------
t = tables("runs/week7_report.txt")[0]
levels = ["remember", "understand", "apply", "analyze"]
mat = [[int(x) for x in r[1:5]] for r in t[1]]
save_csv(f"{RES}/week7_confusion.csv", ["requested"] + levels + ["n", "recall"], t[1])
fig_, ax = plt.subplots(figsize=(4.8, 4))
ax.imshow([[v / max(sum(r), 1) for v in r] for r in mat], cmap="Blues", vmin=0, vmax=1)
for i, r in enumerate(mat):
    for j, v in enumerate(r):
        ax.text(j, i, v, ha="center", va="center", color="white" if v / max(sum(r), 1) > 0.5 else "black")
ax.set_xticks(range(4), levels, rotation=30)
ax.set_yticks(range(4), levels)
ax.set_xlabel("produced (classifier)")
ax.set_ylabel("requested")
ax.set_title("Week 7: requested vs produced Bloom level")
fig("fig05_week7_bloom_confusion")
dist = re.findall(r"^\s+(zero_shot baseline|RACE gold)\s+(.*?)\s+\(n=(\d+)\)", open("runs/week7_report.txt").read(), re.M)

# ---------- Week 8: distractors ----------
hdr, rows = tables("runs/week8_report.txt")[0]
save_csv(f"{RES}/week8_distractors_by_model.csv", hdr, rows)
pool = re.findall(r"^\s+(\w+)\s+n=(\d+)\s+collision\s+(\d+)%\s+closed-book\s+(\d+)%\s+format cue\s+(\d+)%\s+plausibility ([\d.]+)", open("runs/week8_report.txt").read(), re.M)
save_csv(f"{RES}/week8_distractors_by_strategy.csv", ["strategy", "sets", "collision_pct", "closed_book_acc_pct", "format_cue_pct", "plausibility_1_3"], pool)
fig_, axs = plt.subplots(1, 3, figsize=(11, 3.4))
for a, (k, t_) in zip(axs, ((2, "key/distractor collision (%)"), (3, "closed-book accuracy (%), lower = harder to guess"), (5, "judge plausibility (1-3)"))):
    a.bar([p[0] for p in pool], [float(p[k]) for p in pool], color=[C[4] if p[0] == "gold" else C[0] for p in pool])
    a.set_title(t_, fontsize=9)
    a.tick_params(axis="x", rotation=30)
fig("fig06_week8_distractors")

# ---------- Week 9a: structural ----------
hdr, rows = tables("runs/week9_structural.txt")[0]
save_csv(f"{LLM}/structural_checks.csv", hdr, rows)
main = [r for r in rows if r[1] in ("zero_shot", "-")]
fig_, ax = plt.subplots(figsize=(7.5, 3.6))
for j, (k, name) in enumerate(((3, "round-trip"), (7, "length cue"), (8, "closed-book"))):
    ax.bar([i + j * 0.27 for i in range(len(main))], [pct(r[k]) for r in main], 0.27, label=name, color=C[j])
ax.set_xticks([i + 0.27 for i in range(len(main))], [r[0] for r in main])
ax.set_title("Week 9: structural checks, zero-shot items vs RACE gold (%)")
ax.legend(fontsize=8)
fig("fig07_week9_structural")

# ---------- Week 9b: judge ----------
txt = open("runs/week9_judge.txt").read()
pos = tables("runs/week9_judge.txt")[0]
save_csv(f"{LLM}/judge_position_bias.csv", pos[0], pos[1])
sp = re.findall(r"^\s+(\S+)\s+([+-][\d.]+)\s+95% CI \[([+-][\d.]+), ([+-][\d.]+)\]\s+\(own n=(\d+)\)", txt, re.M)
save_csv(f"{LLM}/judge_self_preference.csv", ["judge", "own_minus_other_leniency", "ci_low", "ci_high", "own_items"], sp)
vb = re.findall(r"^\s+(\S+)\s+rho\(length\) ([+-][\d.]+)\s+slope ([+-][\d.]+)/word\s+rank corr raw vs length-controlled ([\d.]+)", txt, re.M)
save_csv(f"{LLM}/judge_verbosity.csv", ["judge", "rho_length", "slope_per_word", "rank_corr_raw_vs_length_controlled"], vb)
ag = re.findall(r"^\s+(\S+) vs (\S+): ([\d.]+)", txt, re.M)
save_csv(f"{LLM}/judge_agreement.csv", ["judge_a", "judge_b", "spearman"], ag)
fig_, ax = plt.subplots(figsize=(6, 2.8))
for i, (j, d, lo, hi, n) in enumerate(sp):
    ax.errorbar(float(d), i, xerr=[[float(d) - float(lo)], [float(hi) - float(d)]], fmt="o", color=C[1], capsize=4)
ax.axvline(0, color="k", lw=0.8)
ax.set_yticks(range(len(sp)), [s[0] for s in sp])
ax.set_title("Judge self-preference (own minus other items), 95% CI")
fig("fig08_judge_self_preference")

# ---------- Week 10: human vs signals ----------
an = open("runs/week10_analyze.txt").read()
sig = re.findall(r"^(\w+?)\s*(composite|answerability)\s+(-?[\d.]+)\s+\[(-?[\d.]+), (-?[\d.]+)\]", an, re.M)
rows = []
for s, h, rho, lo, hi in sig:
    ok = abs(float(rho)) >= 0.40 and (float(lo) > 0 or float(hi) < 0)
    rows.append([s, h, rho, lo, hi, "clears rule" if ok else "descriptive only"])
save_csv(f"{HUM}/signal_validation.csv", ["signal", "human_score", "spearman", "ci_low", "ci_high", "verdict_prereg_rule"], rows)
fig_, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
names = ["rouge_l", "bertscore", "copy", "qa_correct", "judge_composite", "judge_answerability"]
for a, h in zip(axs, ("composite", "answerability")):
    for i, n in enumerate(names):
        r = [x for x in rows if x[0] == n and x[1] == h][0]
        a.errorbar(float(r[2]), i, xerr=[[float(r[2]) - float(r[3])], [float(r[4]) - float(r[2])]], fmt="o", capsize=3,
                   color=C[2] if r[5] == "clears rule" else C[4])
    a.axvline(0.4, color="r", ls="--", lw=0.8), a.axvline(0, color="k", lw=0.6)
    a.set_title(f"Spearman vs human {h} (n=40)")
    a.set_yticks(range(len(names)), names)
fig("fig09_week10_signal_validity")

# human item-level join
key = {r["item_id"]: r for r in csv.DictReader(open("week10/key.csv", encoding="utf-8"))}
H = []
for r in csv.DictReader(open("week10/ratings.csv", encoding="utf-8")):
    k = key[r["item_id"]]
    h = {c: int(r[c]) for c in CRITERIA}
    H.append({"item_id": r["item_id"], "source": k["source"], "model": k["model"].split("/")[-1], "condition": k["condition"],
              "own_answer": r["own_answer"], "key": k["key"], "matches_key": int(r["own_answer"] == k["key"]),
              "item_codes": r["item_codes"], "acceptable": int(not r["item_codes"].strip()), **h,
              "human_composite": round(sum(h.values()) / 3, 3), "qa_correct": k["qa_correct"], "rouge_l": k["rouge_l"],
              "bertscore": k["bertscore"], "copy": k["copy"], "judge_composite": k["judge_composite"],
              "judge_answerability": k["judge_answerability"]})
save_csv(f"{HUM}/ratings_joined.csv", list(H[0]), [list(x.values()) for x in H])
sm = []
for name, sel in (("gold", lambda x: x["source"] == "gold"), ("generated", lambda x: x["source"] == "generated"),
                  *((f"generated: {m}", (lambda m: lambda x: x["source"] == "generated" and x["model"] == m)(m)) for m in sorted({x["model"] for x in H if x["source"] == "generated"}))):
    g_ = [x for x in H if sel(x)]
    sm.append([name, len(g_), *(round(mean([x[c] for x in g_]), 2) for c in CRITERIA), round(mean([x["human_composite"] for x in g_]), 2),
               round(100 * mean([x["acceptable"] for x in g_])), round(100 * mean([x["matches_key"] for x in g_]))])
save_csv(f"{HUM}/human_summary.csv", ["group", "items", *CRITERIA, "composite", "acceptable_pct", "own_answer_matches_key_pct"], sm)
codes = Counter(c for x in H for c in re.split(r"[,;\s]+", x["item_codes"].strip()) if c)
save_csv(f"{HUM}/item_code_counts.csv", ["code", "items"], sorted(codes.items()))
dist = [[c, s, sum(x[c] == s for x in H)] for c in CRITERIA for s in (1, 2, 3)]
save_csv(f"{HUM}/score_distribution.csv", ["criterion", "score", "items"], dist)
fig_, axs = plt.subplots(1, 2, figsize=(10, 3.4))
for j, c in enumerate(CRITERIA):
    axs[0].bar([i + j * 0.27 for i in (1, 2, 3)], [sum(x[c] == s for x in H) for s in (1, 2, 3)], 0.27, label=c, color=C[j])
axs[0].set_xticks([1.27, 2.27, 3.27], ["1", "2", "3"])
axs[0].set_title("Human scores (40 items)")
axs[0].legend(fontsize=8)
for j, src in enumerate(("gold", "generated")):
    g_ = [x for x in H if x["source"] == src]
    axs[1].bar([i + j * 0.38 for i in range(3)], [mean([x[c] for x in g_]) for c in CRITERIA], 0.38, label=src, color=C[4] if src == "gold" else C[0])
axs[1].set_xticks([0.19, 1.19, 2.19], ["grammaticality", "answerability", "relevance"])
axs[1].set_title("Gold vs generated (mean score)")
axs[1].legend(fontsize=8)
fig("fig10_human_ratings")
fig_, ax = plt.subplots(figsize=(4.6, 4))
ax.scatter([x["human_composite"] + (hash(x["item_id"]) % 7 - 3) * 0.01 for x in H], [float(x["judge_composite"]) for x in H],
           c=[C[4] if x["source"] == "gold" else C[0] for x in H], s=22)
ax.set_xlabel("human composite (1-3)")
ax.set_ylabel("judge composite (mean of 3 judges x 2 orders)")
ax.set_title(f"Judge vs human, rho={spearman([x['human_composite'] for x in H], [float(x['judge_composite']) for x in H]):.2f}")
fig("fig11_judge_vs_human")

# ---------- Week 11 ----------
hdr, rows = tables("runs/week11_compare.txt")[0]
save_csv(f"{RES}/week11_conditioned_vs_unconditioned.csv", hdr, rows)
bl = re.findall(r"^\s+(zero_shot|uncond)\s+remember (\d+)% +understand (\d+)% +apply (\d+)% +analyze (\d+)% +\(n=(\d+)\)", open("runs/week11_compare.txt").read(), re.M)
save_csv(f"{RES}/week11_bloom_distribution.csv", ["condition", "remember_pct", "understand_pct", "apply_pct", "analyze_pct", "n"], bl)
fig_, axs = plt.subplots(1, 3, figsize=(12, 3.5))
ms = sorted({r[0] for r in rows})
for j, c in enumerate(("zero_shot", "uncond")):
    for a, col in zip(axs[:2], (4, 8)):
        a.bar([i + j * 0.38 for i in range(len(ms))], [[num(x[col]) if col == 8 else pct(x[col]) for x in rows if x[0] == m and x[1] == c][0] for m in ms], 0.38,
              label="passage-conditioned" if c == "zero_shot" else "no passage", color=C[j])
axs[0].set_title("supported by passage (%)")
axs[0].set_ylim(0, 135)
axs[1].set_title("redundancy (mean pairwise Jaccard)")
for a in axs[:2]:
    a.set_xticks([i + 0.19 for i in range(len(ms))], ms, fontsize=8)
axs[0].legend(fontsize=8)
for j, (c, *v, n) in enumerate(bl):
    axs[2].bar([i + j * 0.38 for i in range(4)], [float(x) for x in v], 0.38, label="passage-conditioned" if c == "zero_shot" else "no passage", color=C[j])
axs[2].set_xticks([0.19, 1.19, 2.19, 3.19], levels, fontsize=8)
axs[2].set_title("Bloom level distribution (%)")
fig("fig12_week11_conditioned_vs_unconditioned")

# ---------- Week 12 ----------
hdr, rows = tables("runs/week12_report.txt")[0]
save_csv(f"{RES}/week12_failure_modes.csv", hdr, rows)
pooled = re.findall(r"^\s+(zero_shot|cot|uncond)\s+n=(\d+)\s+(.*?)\s+clean=(\d+)", open("runs/week12_report.txt").read(), re.M)
modes = ["unanswerable", "factually_wrong", "answer_leakage", "trivially_guessable", "off_objective", "source_absent"]
out = []
for c, n, kv, clean in pooled:
    d = dict(re.findall(r"(\w+)=(\d+)", kv))
    out.append([c, n, *(d[m] for m in modes), clean])
save_csv(f"{RES}/week12_failure_modes_pooled.csv", ["condition", "items"] + modes + ["clean"], out)
fig_, ax = plt.subplots(figsize=(8, 3.8))
for j, m in enumerate(modes):
    ax.bar([i + j * 0.14 for i in range(3)], [100 * int(o[2 + j]) / int(o[1]) for o in out], 0.14, label=m.replace("_", " "), color=(C + ["#cc3333", "#dd9"])[j])
ax.set_xticks([0.35, 1.35, 2.35], [o[0] for o in out])
ax.set_ylabel("% of items")
ax.set_title("Week 12: failure modes by condition")
ax.legend(fontsize=7, ncol=2)
fig("fig13_week12_failure_modes")

# ---------- tokens ----------
import glob
tok = defaultdict(lambda: defaultdict(int))
for f in sorted(glob.glob("runs/*.jsonl")):
    n = os.path.basename(f)[:-6]
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        if "key" in r and r.get("usage"):
            tok[n][r["model"].split("/")[-1]] += r["usage"]["total_tokens"]
for r in map(json.loads, open("generations.jsonl", encoding="utf-8")):
    tok["week3_generation"][r["model"].split("/")[-1]] += (r["usage"] or {}).get("total_tokens", 0)
mods = ["gpt-oss-120b", "gpt-oss-20b", "qwen3.8-27b", "allam-2-7b"]
save_csv(f"{MOD}/tokens_by_stage.csv", ["stage"] + mods, [[s] + [tok[s].get(m, 0) for m in mods] for s in sorted(tok)])
fig_, ax = plt.subplots(figsize=(8, 3.8))
stages = sorted(tok)
bottom = [0] * len(stages)
for j, m in enumerate(mods):
    v = [tok[s].get(m, 0) / 1000 for s in stages]
    ax.bar(stages, v, bottom=bottom, label=m, color=C[j])
    bottom = [b + x for b, x in zip(bottom, v)]
ax.set_ylabel("thousand tokens")
ax.tick_params(axis="x", rotation=60, labelsize=7)
ax.set_title("Tokens used per stage and model (cached calls only)")
ax.legend(fontsize=8)
fig("fig14_tokens_by_stage")
print("report tables and", len(glob.glob(f"{FIG}/*.png")), "figures written to", R)
