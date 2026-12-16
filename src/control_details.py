"""
control_details.py: the extra numbers in paper v2 that are not in
results/nm_reports_v2/v2_report.md. CPU only, about ten seconds.

    selfcorr   share of first-attempt traces with a retracted equation
               ("wait", "let me recalculate", ...), per setting (Section 8)
    split      control experiment on Qwen3.5-4B / GSM8K-Platinum: break rate of
               each retry on correct first answers, with the predicted-type arm
               split into targeted prompts and generic fallbacks (Section 5)
    bytype     the same, by the error type the targeted prompt named (Appendix C)

The split and bytype checks score answers against the ORIGINAL GSM8K test
answers, downloaded once from github.com/openai/grade-school-math. GSM8K-Platinum
changes two of the 400 answers, so these counts can differ by one or two from
the Platinum-scored counts in v2_report.md (the paper says so).

Run from the repository root:
    python src/control_details.py
"""
import collections
import glob
import json
import os
import re
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
GOLD = os.path.join(ROOT, "results", "gsm8k_test_original.jsonl")
GOLD_URL = ("https://raw.githubusercontent.com/openai/grade-school-math/master/"
            "grade_school_math/data/test.jsonl")
CONTROL = "nm_qwen35_4b_v3_test_platinum"

RETRACT = re.compile(r"\b(oops|wait[,.!]|let me (re-?check|recalculate|redo|correct)|"
                     r"let'?s (re-?check|recalculate|try again|correct)|"
                     r"that'?s (not right|wrong|incorrect)|i made a mistake|correction:|"
                     r"actually,? (it|the|that) )", re.I)


def jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def store_rows(cell, name):
    return [r for f in sorted(glob.glob(os.path.join(RES, cell + "_s*", name))) for r in jsonl(f)]


def norm(q):
    return re.sub(r"[^a-z0-9]", "", q.lower())


def same(a, g):
    try:
        return abs(float(str(a).replace(",", "")) - float(g)) < 1e-6
    except (TypeError, ValueError):
        return False


def selfcorr():
    print("Self-corrections in first-attempt traces")
    for cell in ("nm_qwen35_4b_v3_test_platinum", "nm_qwen35_4b_v3_test_p1",
                 "nm_qwen35_2b_v3_test_platinum"):
        rows = store_rows(cell, "results.jsonl")
        n = sum(bool(RETRACT.search(r.get("trace") or "")) for r in rows)
        print(f"  {cell:34s} {n:3d}/{len(rows)} = {100 * n / len(rows):.1f}%")


def load_control():
    if not os.path.exists(GOLD):
        print(f"downloading GSM8K test answers -> {GOLD}")
        urllib.request.urlretrieve(GOLD_URL, GOLD)
    gold = {}
    for d in jsonl(GOLD):
        gold[norm(d["question"])] = d["answer"].split("####")[-1].strip().replace(",", "")
    rows = {r["id"]: r for r in store_rows(CONTROL, "results.jsonl")}
    g = {i: gold.get(norm(r["question"])) for i, r in rows.items()}
    missing = sum(v is None for v in g.values())
    correct = {i for i, r in rows.items() if same(r["final_answer"], g[i])}
    print(f"\nControl setting: {len(rows)} questions, {missing} without a GSM8K answer, "
          f"{len(correct)} correct at the first attempt")
    return g, correct


def split(g, correct):
    stat = collections.defaultdict(lambda: [0, 0])
    for p in store_rows(CONTROL, "placebo.jsonl"):
        if p["id"] in correct:
            part = ""
            if p["arm"].startswith("typed"):
                part = "generic fallback" if p["mode"] == "generic" else "targeted prompt"
            key = (p["arm"], part)
            stat[key][1] += 1
            stat[key][0] += not same(p["answer"], g[p["id"]])
    for b in store_rows(CONTROL, "baselines.jsonl"):
        if b["id"] in correct:
            key = (b.get("arm"), "")
            stat[key][1] += 1
            stat[key][0] += not same(b.get("answer") or b.get("final_answer"), g[b["id"]])
    print("Correct first answers broken, by retry")
    for (arm, part), (k, n) in sorted(stat.items()):
        print(f"  {arm:14s} {part:17s} {k:3d}/{n} = {100 * k / n:.1f}%")


def bytype(g, correct):
    stat = collections.defaultdict(lambda: [0, 0])
    for p in store_rows(CONTROL, "placebo.jsonl"):
        if p["id"] in correct and p["mode"] != "generic" and p["arm"] != "told_wrong":
            key = (p["arm"], p["cure_type"])
            stat[key][1] += 1
            stat[key][0] += not same(p["answer"], g[p["id"]])
    print("Correct first answers broken by targeted prompts, by the type named")
    for (arm, t), (k, n) in sorted(stat.items()):
        print(f"  {arm:14s} {t:4s} {k:3d}/{n} = {100 * k / n:.1f}%")


if __name__ == "__main__":
    what = sys.argv[1:] or ["selfcorr", "split", "bytype"]
    if "selfcorr" in what:
        selfcorr()
    if "split" in what or "bytype" in what:
        g, correct = load_control()
        if "split" in what:
            split(g, correct)
        if "bytype" in what:
            bytype(g, correct)
