"""
nm_pilot.py -- the 200-question go/no-go pilot for a new model + test set, BEFORE
the full camera-ready runs. [FIX 2026-12 / NEW-MODEL]

    # one lane per T4, side by side (the notebook does this for you)
    CUDA_VISIBLE_DEVICES=0 python nm_patch.py nm_pilot.py run --arm rp115 &
    CUDA_VISIBLE_DEVICES=1 python nm_patch.py nm_pilot.py run --arm rp100 &
    wait
    python nm_pilot.py report

WHAT IT RUNS
------------
Pass-1 only, on the first N questions of the test set (default: GSM8K-Platinum,
N=200), through the REAL prompt path: strategy 2, 8 exemplars, chat template with
thinking off, the same seeds a train run starts from (GSM8K train[:2000]).
Optionally the exemplar pool of an earlier train run (--pool-jsonl) with 3-stage
retrieval, which is what test-time pass-1 sees.

Two ARMS differ only in the repetition penalty, because that is the one decoding
setting the archive says may be wrong for Qwen:
    rp115   1.15  -- what generation.py used for Llama-2 (the paper's rule)
    rp100   1.00  -- what Qwen's model card asks for
Every other knob is identical. Run one arm per T4; it costs no extra wall-clock.

WHAT IT REPORTS  (python nm_pilot.py report -> pilot_report.json + .md)
-----------------------------------------------------------------------
  extraction health   answer parsed / where it came from ('#### N' line, boxed,
                      appended) / '<think>' leaks / traces with zero equations
  stopping            end-of-turn vs cap vs loop-guard vs stop marker; the cap
                      must not bind (TR contamination)
  accuracy            pass-1 accuracy with a 95% Wilson interval, per arm, plus
                      a paired McNemar test between the arms
  gold-in-trace       wrong traces whose text contains the gold value (a parser
                      or retraction problem, not a reasoning one) -- listed
  failure types       the instrument's diagnosis of each wrong trace, crossed
                      with the stop reason
  probe faithfulness  mpv_offline_check on these traces: testable share, and
                      P(program == gold') for correct vs wrong traces. Uses the
                      GOLD <<...>> annotations -- scoring only, never inference.
  speed               seconds per generation and projected hours for the full plan
and a VERDICT per arm with the thresholds below, plus which arm to keep.

Resumable: every finished question is appended to <out>/<arm>/rows.jsonl at once;
re-running the same command skips questions already done.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import statistics as st
import sys
import time
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_DIR))

ARMS = {"rp115": 1.15, "rp100": 1.00}

# go / no-go thresholds (per arm)
MIN_PARSE = 0.98          # an answer was extracted
MAX_CAP = 0.03            # generation hit max_new_tokens
MAX_THINK = 0             # '<think>' leaked into a trace
MAX_GOLD_IN_WRONG = 0.25  # share of wrong traces whose text contains the gold value
MIN_TESTABLE = 0.55       # probe could build a program (Llama-2: 0.66)
MIN_FIDELITY_GAP = 0.40   # P(match|correct) - P(match|wrong) (Llama-2: 0.70)


def default_out() -> Path:
    return Path("/kaggle/working/pilot") if Path("/kaggle/working").exists() \
        else REPO_DIR.parent / "pilot"


# --------------------------------------------------------------------------- run
def run(a) -> None:
    import kaggle_run as K
    import generation as G
    import nm_patch as NP
    from extraction import extract_final_answer, extract_equations, latex_to_plain
    from categorizer import QuestionCategorizer

    if a.model:
        NP.activate(a.model)
    elif not NP._ACTIVE:
        NP.activate(None)
    rp = ARMS[a.arm] if a.repetition_penalty is None else a.repetition_penalty
    out = Path(a.out) / a.arm
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "rows.jsonl"
    done = set()
    if rows_path.exists():
        done = {json.loads(l)["id"] for l in open(rows_path) if l.strip()}
    os.environ["FADE_TEST_DATASET"] = a.dataset

    G.set_exemplar_budget(8)
    token = K.resolve_hf_token(a.secret_name)
    K.verify_identity_and_access(token)
    test = K._load_split("test", a.n)[: a.n]
    if a.shard:
        k, m = (int(x) for x in a.shard.split("/"))
        test = [p for i, p in enumerate(test) if i % m == k]
    train = K._load_split("train", a.seed_pool)
    manual, _ = K.build_seeds_and_eval_order(train[: a.seed_pool], a.seed_pool)
    seeds = manual.get(2, [])
    pool, knn = [], None
    if a.pool_jsonl:
        pool = [json.loads(l) for l in open(a.pool_jsonl) if l.strip()]
        knn = K._retrieval_fn("3stage")
    todo = [p for i, p in enumerate(test) if _qid(p, i) not in done]
    print(f"  arm {a.arm} (repetition_penalty={rp}) | {a.dataset} | {len(test)} questions, "
          f"{len(done)} already done | seeds {len(seeds)} | pool {len(pool)}")
    if not todo:
        print("  nothing to do")
        return

    model, tok = K.load_model(token)
    G.REPETITION_PENALTY = float(rp)          # after load_model: the ARM decides
    gen = G.ExemplarGenerator(model=model, tokenizer=tok)
    cat = QuestionCategorizer()
    meta = {"arm": a.arm, "repetition_penalty": rp, "model": K.MODEL_ID,
            "dataset": a.dataset, "n": a.n, "max_new_tokens": a.max_new_tokens,
            "settings": NP._settings(), "pool_jsonl": a.pool_jsonl, "shard": a.shard}
    (out / f"meta{'_' + a.shard.replace('/', 'of') if a.shard else ''}.json").write_text(
        json.dumps(meta, indent=2))

    # the rendered prompt of the first question, for eyeballing
    p0 = test[0]
    prompt, _ = G._build_prompt(2, p0["question"], seeds, pool, cat.categorize(p0["question"]), knn)
    enc = G._to_chat_prompt(tok, prompt) if G.CHAT_MODE else prompt
    (out / "first_prompt.txt").write_text(enc)
    if "<think>" in enc[-200:] and "</think>" not in enc[-200:]:
        raise SystemExit("  FAIL: the prompt leaves <think> open -- thinking is ON")

    with open(rows_path, "a") as f:
        for p in todo:
            i = test.index(p)
            qid = _qid(p, i)
            t0 = time.time()
            res = gen.generate(p["question"], 2, manual_exemplars=seeds, pool_exemplars=pool,
                               category_info=cat.categorize(p["question"]),
                               max_new_tokens=a.max_new_tokens, return_logprobs=False,
                               knn_fn=knn)
            dt = time.time() - t0
            tr = res["trace"]
            ans = extract_final_answer(tr)
            gold = float(p["gold_answer"])
            ok = ans is not None and math.isclose(float(ans), gold, rel_tol=1e-6, abs_tol=1e-6)
            comps, label, diag, _ = K.score_trace(p["question"], tr, p["answer"], gold)
            row = {
                "id": qid, "index": i, "question": p["question"], "gold_solution": p["answer"],
                "gold_answer": gold, "trace": tr, "answer": ans, "correct": ok,
                "hash_appended": bool(res.get("hash_appended")),
                "answer_source": _answer_source(tr, res.get("hash_appended")),
                "stop": res.get("stop") or {}, "sec": round(dt, 2),
                "num_tokens": res.get("num_tokens"),
                "n_equations": len(extract_equations(tr)),
                "think_leak": ("<think>" in tr) or ("</think>" in tr),
                "gold_in_trace": (not ok) and _value_in_text(gold, tr),
                "label": getattr(label, "value", str(label)),
                "diagnosis": _diag_type(diag) if not ok else None,
                "cleaning_status": p.get("cleaning_status"),
                "perturbation_type": p.get("perturbation_type"),
                "exemplars": res.get("exemplars"), "decoding": res.get("decoding"),
            }
            f.write(json.dumps(row) + "\n")
            f.flush()
            s = row["stop"].get("reason", "?")
            print(f"  [{a.arm} {i:>3}] {dt:5.1f}s {row['num_tokens'] or 0:>4} tok  stop={s:<9} "
                  f"ans {ans!s:<10} gold {gold:<8g} {'OK' if ok else 'x '} "
                  f"{row['diagnosis'] or ''}", flush=True)
    print(f"  arm {a.arm} done -> {rows_path}")


def _qid(p, i) -> str:
    gi = p.get("gsm8k_index")
    return f"q{gi:05d}" if gi is not None else f"i{p.get('platinum_index', i):05d}"


def _diag_type(diag):
    if diag is None:
        return "NONE"
    if isinstance(diag, dict):
        return str(diag.get("type"))
    t = getattr(diag, "ftype", None) or getattr(diag, "type", None)
    return getattr(t, "value", str(t)) if t is not None else str(diag)[:20]


def _answer_source(trace: str, appended) -> str:
    from extraction import RE_HASH_LINE, RE_BOXED_ANY
    if appended:
        return "appended"
    if RE_HASH_LINE.search(trace or ""):
        return "hash_line"
    if RE_BOXED_ANY.search(trace or ""):
        return "boxed"
    return "other"


def _value_in_text(v: float, text: str) -> bool:
    from extraction import extract_values, latex_to_plain
    try:
        vals = extract_values(latex_to_plain(text))
    except Exception:
        return False
    return any(math.isclose(v, x, rel_tol=1e-6, abs_tol=1e-6) for x in vals)


# ------------------------------------------------------------------------ report
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def probe_fidelity(rows: list[dict], n_probes: int = 2) -> dict:
    """mpv_offline_check on the pilot traces (gold annotations = scoring only)."""
    import mpv
    import ctc as CTC
    st_, fid = collections.Counter(), collections.Counter()
    for r in rows:
        if not r.get("gold_solution") or "<<" not in r["gold_solution"]:
            continue
        q, t, c = r["question"], r["trace"], bool(r["correct"])
        probes = mpv.make_probes(q, [t], n_probes=n_probes)
        st_["n"] += 1
        st_["testable"] += bool(probes)
        for p in probes:
            pred = mpv.execute(t, p.subs, r["answer"])
            g = CTC.perturbed_gold(r["gold_solution"], p.target_value, p.new_value)
            if pred is None or g is None:
                fid[("abstain", c)] += 1
                continue
            fid[("match" if mpv._close(pred, g) else "mismatch", c)] += 1
    out = {"n": st_["n"], "testable": st_["testable"] / max(st_["n"], 1)}
    for c, nm in ((True, "correct"), (False, "wrong")):
        m, mm = fid[("match", c)], fid[("mismatch", c)]
        out[f"p_match_{nm}"] = m / max(m + mm, 1)
        out[f"n_{nm}"] = m + mm
    out["gap"] = out["p_match_correct"] - out["p_match_wrong"]
    return out


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    k = sum(r["correct"] for r in rows)
    wrong = [r for r in rows if not r["correct"]]
    stops = collections.Counter(r["stop"].get("reason", "unknown") for r in rows)
    secs = [r["sec"] for r in rows[1:]] or [r["sec"] for r in rows]
    toks = sorted((r["num_tokens"] or 0) for r in rows)
    s = {
        "n": n, "accuracy": k / max(n, 1), "accuracy_ci95": wilson(k, n),
        "parse_rate": sum(r["answer"] is not None for r in rows) / max(n, 1),
        "answer_source": dict(collections.Counter(r["answer_source"] for r in rows)),
        "hash_appended_rate": sum(r["hash_appended"] for r in rows) / max(n, 1),
        "think_leaks": sum(r["think_leak"] for r in rows),
        "zero_equation_traces": sum(r["n_equations"] == 0 for r in rows),
        "stop_reasons": dict(stops),
        "cap_rate": stops.get("cap", 0) / max(n, 1),
        "loopguard_rate": stops.get("loopguard", 0) / max(n, 1),
        "n_wrong": len(wrong),
        "gold_in_wrong_trace": sum(r["gold_in_trace"] for r in wrong),
        "gold_in_wrong_share": sum(r["gold_in_trace"] for r in wrong) / max(len(wrong), 1),
        "failure_types": dict(collections.Counter(r["diagnosis"] for r in wrong)),
        "failure_type_by_stop": {f"{a}|{b}": v for (a, b), v in collections.Counter(
            (r["diagnosis"], r["stop"].get("reason", "?")) for r in wrong).items()},
        "prompt_tokens_max": max((r["stop"].get("prompt_tokens") or 0) for r in rows) if rows else None,
        "sec_per_gen": st.mean(secs) if secs else None,
        "tokens_median": toks[n // 2] if n else None, "tokens_p95": toks[int(0.95 * (n - 1))] if n else None,
        "probe": probe_fidelity(rows),
    }
    if any(r.get("cleaning_status") for r in rows):
        by = collections.defaultdict(list)
        for r in rows:
            by[r.get("cleaning_status")].append(r["correct"])
        s["accuracy_by_cleaning_status"] = {kk: (sum(v) / len(v), len(v)) for kk, v in by.items()}
    sp = s["sec_per_gen"] or 0
    s["projected_hours_per_lane"] = {
        "train shard (250 q + ~25% retried)": round(250 * 1.35 * sp / 3600, 1),
        "test shard (200 q + retries + 1 probe)": round(200 * 2.1 * sp / 3600, 1),
    }
    s["checks"] = {
        "parse_rate": (s["parse_rate"] >= MIN_PARSE, f">= {MIN_PARSE}"),
        "cap_rate": (s["cap_rate"] <= MAX_CAP, f"<= {MAX_CAP}"),
        "think_leaks": (s["think_leaks"] <= MAX_THINK, f"<= {MAX_THINK}"),
        "gold_in_wrong_share": (s["gold_in_wrong_share"] <= MAX_GOLD_IN_WRONG, f"<= {MAX_GOLD_IN_WRONG}"),
        "probe_testable": (s["probe"]["testable"] >= MIN_TESTABLE, f">= {MIN_TESTABLE}"),
        "probe_fidelity_gap": (s["probe"]["gap"] >= MIN_FIDELITY_GAP, f">= {MIN_FIDELITY_GAP}"),
    }
    failed = [kk for kk, (ok, _) in s["checks"].items() if not ok]
    s["verdict"] = "GO" if not failed else "FIX FIRST: " + ", ".join(failed)
    return s


def report(a) -> dict:
    root = Path(a.out)
    arms = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir() and (p / "rows.jsonl").exists()):
        rows, seen = [], set()
        for l in open(d / "rows.jsonl"):
            if l.strip():
                r = json.loads(l)
                if r["id"] not in seen:
                    seen.add(r["id"])
                    rows.append(r)
        arms[d.name] = rows
    if not arms:
        raise SystemExit(f"  no <arm>/rows.jsonl under {root}")
    rep = {"arms": {k: summarise(v) for k, v in arms.items()}}
    if len(arms) == 2:
        (n1, r1), (n2, r2) = arms.items()
        a1 = {r["id"]: r["correct"] for r in r1}
        a2 = {r["id"]: r["correct"] for r in r2}
        common = sorted(set(a1) & set(a2))
        b = sum(a1[i] and not a2[i] for i in common)
        c = sum(a2[i] and not a1[i] for i in common)
        rep["paired"] = {"arms": [n1, n2], "n_common": len(common),
                         f"{n1}_only_correct": b, f"{n2}_only_correct": c,
                         "mcnemar_exact_p": mcnemar_exact(b, c)}
        s1, s2 = rep["arms"][n1], rep["arms"][n2]
        better = n1 if s1["accuracy"] >= s2["accuracy"] else n2
        sig = rep["paired"]["mcnemar_exact_p"] < 0.05
        rep["recommendation"] = (
            f"keep {better} (accuracy difference significant, McNemar p<0.05)" if sig else
            "no significant accuracy difference: keep rp100 (Qwen's documented setting) unless "
            "only rp115 passes the checks above")
    (root / "pilot_report.json").write_text(json.dumps(rep, indent=2, default=str))
    md = _markdown(rep, arms)
    (root / "pilot_report.md").write_text(md)
    print(md)
    return rep


def _markdown(rep, arms) -> str:
    L = ["# Pilot report", ""]
    for name, s in rep["arms"].items():
        lo, hi = s["accuracy_ci95"]
        L += [f"## Arm {name}: {s['verdict']}", "",
              f"- questions: {s['n']} | accuracy {s['accuracy']:.1%} (95% CI {lo:.1%}-{hi:.1%})",
              f"- answer parsed: {s['parse_rate']:.1%} | sources {s['answer_source']} | "
              f"'####' appended on {s['hash_appended_rate']:.1%}",
              f"- think leaks: {s['think_leaks']} | traces with zero equations: {s['zero_equation_traces']} | "
              f"longest prompt {s['prompt_tokens_max']} tokens (limit 16384)",
              f"- stop reasons: {s['stop_reasons']} (cap {s['cap_rate']:.1%}, loop-guard {s['loopguard_rate']:.1%})",
              f"- wrong traces: {s['n_wrong']} | containing the gold value: {s['gold_in_wrong_trace']} "
              f"({s['gold_in_wrong_share']:.0%})",
              f"- failure types: {s['failure_types']}",
              f"- probe: testable {s['probe']['testable']:.1%} | P(match|correct) "
              f"{s['probe']['p_match_correct']:.1%} (n={s['probe']['n_correct']}) | P(match|wrong) "
              f"{s['probe']['p_match_wrong']:.1%} (n={s['probe']['n_wrong']}) | gap {s['probe']['gap']:.2f}",
              f"- speed: {s['sec_per_gen'] or 0:.1f} s/generation | median {s['tokens_median']} tokens, "
              f"p95 {s['tokens_p95']} | projected {s['projected_hours_per_lane']}",
              "", "| check | value ok? | threshold |", "|---|---|---|"]
        L += [f"| {k} | {'yes' if ok else 'NO'} | {thr} |" for k, (ok, thr) in s["checks"].items()]
        if s.get("accuracy_by_cleaning_status"):
            L += ["", f"- accuracy by Platinum cleaning_status: {s['accuracy_by_cleaning_status']}"]
        gi = [r for r in arms[name] if r.get("gold_in_trace")][:5]
        if gi:
            L += ["", "Wrong traces that contain the gold value (first 5, last 200 chars):"]
            L += [f"- {r['id']} gold {r['gold_answer']:g}, read {r['answer']}: "
                  f"`{r['trace'][-200:].replace(chr(10), ' / ')}`" for r in gi]
        L.append("")
    if "paired" in rep:
        L += ["## Arms compared", "", f"- {rep['paired']}", f"- **{rep['recommendation']}**", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", default=None, help="preset (qwen35-4b, qwen35-9b, qwen35-9b-4bit) or HF id")
    r.add_argument("--dataset", default="gsm8k_platinum",
                   help="gsm8k_platinum | gsm8k | gsm_symbolic | gsm_symbolic_p1 | gsm_symbolic_p2 | gsm_plus")
    r.add_argument("--n", type=int, default=200)
    r.add_argument("--arm", default="rp100", choices=sorted(ARMS))
    r.add_argument("--repetition-penalty", type=float, default=None, help="override the arm's value")
    r.add_argument("--max-new-tokens", type=int, default=1024)
    r.add_argument("--seed-pool", type=int, default=2000)
    r.add_argument("--pool-jsonl", default=None, help="pool.jsonl of a train run (3-stage retrieval)")
    r.add_argument("--shard", default=None, help="k/m: run every m-th question starting at k")
    r.add_argument("--secret-name", default="HF_TOKEN")
    r.add_argument("--out", default=str(default_out()))
    p = sub.add_parser("report")
    p.add_argument("--out", default=str(default_out()))
    p.add_argument("--model", default=None, help=argparse.SUPPRESS)   # ignored (nm_patch adds it)
    a = ap.parse_args()
    (run if a.cmd == "run" else report)(a)


if __name__ == "__main__":
    main()
