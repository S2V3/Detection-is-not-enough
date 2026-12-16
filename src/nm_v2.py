"""
nm_v2.py -- the paper-v2 analyses. CPU only, on stores that already exist.

    gate     probe-gated repair: accept a retried answer only when the probe
             supports it. Uses the probes already in mpv_probes.jsonl -- the
             probes are variants of the QUESTION, so any trace of that question
             (pass-1, typed retry, generic retry) can be executed on them.
    damage   typed vs generic retry on the SAME flagged questions: exact McNemar
             on the correct answers each one breaks (and the wrong ones it fixes),
             and what the typed retry did to the correct answers it broke.
    regime   the break-even rule per retry arm: break-even precision D/(R+D)
             from held-out, predicted sign of the gain at the detector's
             precision, and what test shows. Two arms with very different D give
             the rule a prediction it can fail.
    uplift   per-question rule: retry iff p(x) R(x) > (1 - p(x)) D(x), with
             p, R, D fitted per question (logistic regression on trace
             features), cross-fitted so no row is scored by a model that saw it.
             Compared with one global threshold chosen the same way.
    report   all of the above for several cells -> one markdown file + JSON.

Every cell is given as LABEL=TEST_STORE,GOLD_JSONL[,HELDOUT_STORE]. Gold is
opened only here, to score. Nothing is generated.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

TYPES = ("AL", "WP", "SM", "CE")


# ----------------------------------------------------------------------- loading
def _jsonl(p):
    p = Path(p)
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def _gold(path):
    return {d["question"]: d for d in _jsonl(path)} if path else {}


def load_cell(store, gold_path=None):
    """One dict per scored question. c1/ct/cg = pass-1 / typed retry / generic
    retry correct; v1/vt/vg = probe verdict of that trace (support, refute, None)."""
    import kaggle_run as K
    import mpv
    from extraction import extract_final_answer as fa
    store = Path(store)
    gold = _gold(gold_path)
    probes = defaultdict(dict)
    for d in _jsonl(store / "mpv_probes.jsonl"):
        if d.get("exemplar_mode", "natural") != "natural" or d.get("model_answer") is None:
            continue
        key = (round(float(d["target_value"]), 6), round(float(d["new_value"]), 6))
        probes[d["id"]][key] = mpv.Probe.from_dict(d)
    gen = {d["id"]: d for d in _jsonl(store / "baselines.jsonl") if d.get("arm") == "generic"}
    plc = defaultdict(dict)                       # id -> arm -> placebo row (run_placebo.py)
    for d in _jsonl(store / "placebo.jsonl"):
        plc[d["id"]][d["arm"]] = d
    out = []
    for r in _jsonl(store / "results.jsonl"):
        if "p_wrong" not in r:
            continue
        q = r["question"]
        if "correct" in r:                       # held-out: scored in the store
            g = {"answer": r.get("gold_solution"), "gold_answer": r.get("gold_answer")}
        else:
            g = gold.get(q)
        if not g or g.get("gold_answer") is None:
            continue

        def ok(t):
            return bool(K.score_trace(q, t or "", g["answer"], g["gold_answer"])[0].correct)
        pr = [probes[r["id"]][k] for k in sorted(probes.get(r["id"], {}))]

        def ver(t):
            return mpv.verdict(q, t, fa(t), pr) if pr else None
        tr = r.get("trace") or ""
        it = {"id": r["id"], "question": q, "p": float(r["p_wrong"]),
              "flagged": bool(r.get("flagged")), "threshold": r.get("threshold"),
              "c1": r["correct"] if "correct" in r else ok(tr), "a1": fa(tr),
              "v1": ver(tr) if pr else None, "n_probes": len(pr),
              "ptype": r.get("predicted_type"), "tconf": r.get("type_confidence") or 0.0,
              "trace": tr}
        if r.get("retry_trace"):
            t = r["retry_trace"]
            it.update(ct=ok(t), at=fa(t), vt=ver(t), cure_type=r.get("cure_type"),
                      cure_mode=r.get("cure_mode"), prefill=bool((r.get("prefill") or "").strip()),
                      symbolic=bool(r.get("symbolic_repair") or r.get("symbolic_repair_post")),
                      retry_len=len(t), retry_trace=t)
        if r["id"] in gen:
            t = gen[r["id"]].get("trace") or ""
            it.update(cg=ok(t), ag=fa(t), vg=ver(t))
        for arm, d in plc.get(r["id"], {}).items():
            it["c_" + arm] = ok(d.get("trace"))
        out.append(it)
    return out


# -------------------------------------------------------------------- statistics
def boot_ci(diffs, B=4000, seed=0):
    rnd = random.Random(seed)
    n = len(diffs)
    if not n:
        return [0, 0]
    s = sorted(sum(diffs[rnd.randrange(n)] for _ in range(n)) for _ in range(B))
    return [s[int(0.025 * B)], s[int(0.975 * B) - 1]]


def binom_two_sided(k, n):
    """Exact two-sided sign test (McNemar on the discordant pairs)."""
    if n == 0:
        return 1.0
    k = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def _net(its, use, key):
    """Per-question change in correctness when the retry `key` replaces pass-1
    on the questions where use(i) is true."""
    d, fix, brk, n = [], 0, 0, 0
    for i in its:
        after = i["c1"]
        if key in i and use(i):
            n += 1
            after = i[key]
            fix += (not i["c1"]) and i[key]
            brk += i["c1"] and (not i[key])
        d.append(int(after) - int(i["c1"]))
    return {"retried": n, "fixed": fix, "broke": brk, "net": sum(d), "ci95": boot_ci(d)}


# --------------------------------------------------------------------------- gate
def gate(its):
    """Probe-gated repair. 'flag' = the shipped detector's flag."""
    pol = {
        "replace (no gate)": lambda i, c, v, a: True,
        "replace if the probe supports the retry": lambda i, c, v, a: i.get(v) == "support" and i.get(a) != i["a1"],
        "replace unless the probe supports pass-1": lambda i, c, v, a: i["v1"] != "support",
    }
    out = {}
    for arm, c, v, a in (("typed", "ct", "vt", "at"), ("generic", "cg", "vg", "ag")):
        for pn, f in pol.items():
            out[f"{arm} | flagged | {pn}"] = _net(its, lambda i, f=f: i["flagged"] and f(i, c, v, a), c)
    # generic retry with NO detector: the probe alone decides (pass-1 refuted, retry supported)
    out["generic | every question | pass-1 refuted and retry supported"] = _net(
        its, lambda i: i["v1"] == "refute" and i.get("vg") == "support" and i.get("ag") != i["a1"], "cg")
    tested = [i for i in its if i["n_probes"]]
    out["_coverage"] = {"questions_with_probes": len(tested), "n": len(its)}
    return out


# ------------------------------------------------------------------------- damage
def damage(its):
    both = [i for i in its if i["flagged"] and "ct" in i and "cg" in i]
    C = [i for i in both if i["c1"]]
    W = [i for i in both if not i["c1"]]
    # correct answers: broken by typed only vs generic only
    t_only = sum((not i["ct"]) and i["cg"] for i in C)
    g_only = sum(i["ct"] and (not i["cg"]) for i in C)
    f_t = sum(i["ct"] and not i["cg"] for i in W)
    f_g = sum(i["cg"] and not i["ct"] for i in W)
    broke = [i for i in C if not i["ct"]]
    why = Counter()
    for i in broke:
        if i.get("at") is None:
            why["typed retry gave no answer"] += 1
        elif i.get("symbolic"):
            why["symbolic repair changed the number"] += 1
        else:
            why["typed retry gave a different wrong answer"] += 1
    return {
        "n_flagged_with_both": len(both),
        "correct": {"n": len(C), "typed_broke": sum(not i["ct"] for i in C),
                    "generic_broke": sum(not i["cg"] for i in C),
                    "typed_only": t_only, "generic_only": g_only,
                    "mcnemar_p": binom_two_sided(t_only, t_only + g_only)},
        "wrong": {"n": len(W), "typed_fixed": sum(i["ct"] for i in W),
                  "generic_fixed": sum(i["cg"] for i in W),
                  "typed_only": f_t, "generic_only": f_g,
                  "mcnemar_p": binom_two_sided(f_t, f_t + f_g)},
        "typed_breaks_by_cure_type": dict(Counter(i.get("cure_type") for i in broke)),
        "typed_breaks_with_prefill": sum(i.get("prefill", False) for i in broke),
        "typed_breaks_how": dict(why),
        "probe_supported_pass1_among_typed_breaks": sum(i["v1"] == "support" for i in broke),
    }


# ------------------------------------------------------------------------ placebo
PLACEBO_ARMS = (("generic (no instruction)", "cg"), ("told wrong", "c_told_wrong"),
                ("typed, random type", "c_typed_random"), ("typed, true type", "c_typed_true"))


def placebo(its):
    """Every question retried under each arm: breaks among correct answers, fixes
    among wrong ones, and paired exact tests between neighbouring arms."""
    keys = [k for _, k in PLACEBO_ARMS]
    rows = [i for i in its if all(k in i for k in keys)]
    if not rows:
        return None
    C = [i for i in rows if i["c1"]]
    W = [i for i in rows if not i["c1"]]
    arms = {}
    for name, k in PLACEBO_ARMS:
        arms[name] = {"broke": sum(not i[k] for i in C), "of_correct": len(C),
                      "fixed": sum(i[k] for i in W), "of_wrong": len(W)}
    pairs = {}
    for (n1, k1), (n2, k2) in zip(PLACEBO_ARMS, PLACEBO_ARMS[1:]):
        b12 = sum((not i[k2]) and i[k1] for i in C)     # broken by the second only
        b21 = sum((not i[k1]) and i[k2] for i in C)
        pairs[f"{n1} -> {n2}"] = {"extra_breaks": b12, "fewer_breaks": b21,
                                   "p": binom_two_sided(b12, b12 + b21)}
    return {"n": len(rows), "arms": arms, "pairs": pairs}


# ------------------------------------------------------------------------- regime
def _rd(its, key):
    Wf = [i for i in its if i["flagged"] and not i["c1"] and key in i]
    Cf = [i for i in its if i["flagged"] and i["c1"] and key in i]
    R = sum(i[key] for i in Wf) / len(Wf) if Wf else float("nan")
    D = sum(not i[key] for i in Cf) / len(Cf) if Cf else float("nan")
    prec = len(Wf) / max(len(Wf) + len(Cf), 1)
    be = D / (R + D) if (R + D) == (R + D) and (R + D) > 0 else None
    return {"R": R, "D": D, "precision": prec, "breakeven_precision": be,
            "n_wrong_flagged": len(Wf), "n_right_flagged": len(Cf)}


def regime(its_te, its_ho=None, reps=200, seed=0):
    """Break-even rule per retry arm as an out-of-sample SIGN prediction.
    R and D are estimated on one random half of the flagged questions; the rule
    (gain iff precision > D/(R+D)) predicts the sign of the gain on the other
    half, whose precision it is given. Repeated over random splits. The generic
    arm is also predicted from the held-out store when it has one."""
    rnd = random.Random(seed)
    out = {}
    for arm, key in (("typed (shipped)", "ct"), ("generic", "cg")):
        full = _rd(its_te, key)
        obs = _net(its_te, lambda i: i["flagged"], key)
        right = n = 0
        for _ in range(reps):
            A, B = [], []
            for i in its_te:
                (A if rnd.random() < 0.5 else B).append(i)
            for X, Y in ((A, B), (B, A)):
                rx, ry = _rd(X, key), _rd(Y, key)
                if rx["breakeven_precision"] is None:
                    continue
                g = sum((not i["c1"]) and i[key] for i in Y if i["flagged"] and key in i) - \
                    sum(i["c1"] and (not i[key]) for i in Y if i["flagged"] and key in i)
                if g == 0:
                    continue
                n += 1
                right += (ry["precision"] > rx["breakeven_precision"]) == (g > 0)
        v = {"test": full, "observed": obs,
             "split_half_sign_accuracy": (right / n) if n else None, "split_half_n": n,
             "rule_on_full_test": None if full["breakeven_precision"] is None else
             ("gain" if full["precision"] > full["breakeven_precision"] else "loss")}
        if its_ho and key == "cg":
            # held-out: generic retry of every row; flags at the held-out's own threshold
            h = _rd(its_ho, key)
            v["heldout"] = h
            if h["breakeven_precision"] is not None:
                ps = "gain" if full["precision"] > h["breakeven_precision"] else "loss"
                v["heldout_prediction"] = ps
                v["heldout_prediction_correct"] = (ps == "gain") == (obs["net"] > 0) if obs["net"] else None
        out[arm] = v
    return out


# ------------------------------------------------------------------------- uplift
def _feats(i, cell_ix, n_cells):
    import mpv
    t = i["trace"]
    tr = mpv._truth(t)
    x = [i["p"], math.log1p(len(t)), i["tconf"], tr if tr is not None else -1.0,
         float(tr is None), mpv.question_coverage(i["question"], t),
         float(i["a1"] is None),
         float(i["a1"] is not None and float(i["a1"]).is_integer())]
    x += [float(i["ptype"] == k) for k in TYPES]
    x += [float(cell_ix == k) for k in range(n_cells)]
    return x


def uplift(cells, key="cg", folds=5, seed=0):
    """cells: [(label, test_items, heldout_items)]. Cross-fitted per-question rule
    vs one global threshold, both chosen on the training folds only."""
    from sklearn.linear_model import LogisticRegression
    import numpy as np
    rows = []                                   # (cell, item, is_test)
    for k, (lab, te, ho) in enumerate(cells):
        rows += [(k, i, True) for i in te if key in i]
        rows += [(k, i, False) for i in (ho or []) if key in i]
    X = np.array([_feats(i, k, len(cells)) for k, i, _ in rows])
    wrong = np.array([not i["c1"] for _, i, _ in rows])
    fixed = np.array([bool(i[key]) and not i["c1"] for _, i, _ in rows])
    broke = np.array([i["c1"] and not i[key] for _, i, _ in rows])
    rng = random.Random(seed)
    fold = [rng.randrange(folds) for _ in rows]
    score = np.zeros(len(rows))
    gt = np.zeros(len(rows), dtype=bool)        # global-threshold decision
    for f in range(folds):
        tr = np.array([fo != f for fo in fold]); te = ~tr

        def fit(mask, y):
            if y[mask].sum() in (0, mask.sum()):
                return lambda Z: np.full(len(Z), y[mask].mean() if mask.sum() else 0.0)
            m = LogisticRegression(C=0.5, max_iter=2000).fit(X[mask], y[mask])
            return lambda Z: m.predict_proba(Z)[:, 1]
        p_m = fit(tr, wrong)
        R_m = fit(tr & wrong, fixed)
        D_m = fit(tr & ~wrong, broke)
        p, R, D = p_m(X[te]), R_m(X[te]), D_m(X[te])
        score[te] = p * R - (1 - p) * D
        # global threshold on p_wrong, per cell, chosen on the training fold
        for k in range(len(cells)):
            mk = np.array([c == k for c, _, _ in rows])
            ps = sorted(set(X[tr & mk, 0].round(4))) + [1.01]
            best = (-1e9, 1.01)
            for t in ps:
                sel = tr & mk & (X[:, 0] >= t)
                g = fixed[sel].sum() - broke[sel].sum()
                if g > best[0]:
                    best = (g, t)
            gt[te & mk] = X[te & mk, 0] >= best[1]
    res = {}
    for k, (lab, _, _) in enumerate(cells):
        mk = [j for j, (c, _, is_te) in enumerate(rows) if c == k and is_te]
        if not mk:
            continue
        d_up = [int(fixed[j] and score[j] > 0) - int(broke[j] and score[j] > 0) for j in mk]
        d_gt = [int(fixed[j] and gt[j]) - int(broke[j] and gt[j]) for j in mk]
        diff = [a - b for a, b in zip(d_up, d_gt)]
        res[lab] = {"n": len(mk), "per_question_rule": {"retried": int(sum(score[j] > 0 for j in mk)),
                                                        "net": sum(d_up), "ci95": boot_ci(d_up)},
                    "global_threshold": {"retried": int(sum(gt[j] for j in mk)),
                                         "net": sum(d_gt), "ci95": boot_ci(d_gt)},
                    "difference": {"net": sum(diff), "ci95": boot_ci(diff)},
                    "oracle_ceiling": int(sum(fixed[j] for j in mk))}
    res["_note"] = (f"retry arm {key}; {folds}-fold cross-fitting over all cells' test and "
                    "held-out rows; a row is only ever scored by models fitted without it")
    return res


# ------------------------------------------------------------------------- report
def _fmt(x, pct=False):
    if x is None or (isinstance(x, float) and x != x):
        return "-"
    return f"{x:.1%}" if pct else (f"{x:+d}" if isinstance(x, int) else f"{x:.3f}")


def report(a):
    cells = []
    for spec in a.cell:
        lab, rest = spec.split("=", 1)
        parts = rest.split(",")
        te, gold = parts[0], (parts[1] if len(parts) > 1 and parts[1] else None)
        ho = parts[2] if len(parts) > 2 and parts[2] else None
        if not (Path(te) / "results.jsonl").exists():
            print(f"  -- {lab}: no store, skipped"); continue
        its = load_cell(te, gold)
        its_ho = load_cell(ho) if ho and (Path(ho) / "results.jsonl").exists() else None
        print(f"  {lab}: {len(its)} scored rows, {sum(not i['c1'] for i in its)} wrong"
              + (f" | held-out {len(its_ho)}" if its_ho else ""))
        cells.append((lab, its, its_ho))
    full = {"cells": {}}
    L = ["# Paper v2 analyses", ""]
    L += ["## 5. Probe-gated repair", "",
          "| cell | policy | retried | fixed | broke | net | 95% CI |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for lab, its, ho in cells:
        g = gate(its)
        full["cells"].setdefault(lab, {})["gate"] = g
        for pn, v in g.items():
            if pn.startswith("_"):
                continue
            L.append(f"| {lab} | {pn} | {v['retried']} | {v['fixed']} | {v['broke']} | {v['net']:+d} | {v['ci95']} |")
    L += ["", "## 2. Typed vs generic retry on the same flagged questions", "",
          "| cell | right answers | broken by typed | by generic | typed-only / generic-only | McNemar p | wrong answers | fixed by typed | by generic | p |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    pool = Counter()
    for lab, its, ho in cells:
        d = damage(its)
        full["cells"][lab]["damage"] = d
        c, w = d["correct"], d["wrong"]
        pool.update({"t": c["typed_only"], "g": c["generic_only"], "ft": w["typed_only"], "fg": w["generic_only"]})
        L.append(f"| {lab} | {c['n']} | {c['typed_broke']} | {c['generic_broke']} | {c['typed_only']} / {c['generic_only']} | "
                 f"{c['mcnemar_p']:.3g} | {w['n']} | {w['typed_fixed']} | {w['generic_fixed']} | {w['mcnemar_p']:.3g} |")
    pp = binom_two_sided(pool["t"], pool["t"] + pool["g"])
    pf = binom_two_sided(pool["ft"], pool["ft"] + pool["fg"])
    full["damage_pooled"] = {"typed_only_breaks": pool["t"], "generic_only_breaks": pool["g"], "p": pp,
                             "typed_only_fixes": pool["ft"], "generic_only_fixes": pool["fg"], "p_fixes": pf}
    L += ["", f"Pooled over cells: correct answers broken only by typed {pool['t']}, only by generic {pool['g']} "
          f"(exact McNemar p = {pp:.3g}). Wrong answers fixed only by typed {pool['ft']}, only by generic {pool['fg']} (p = {pf:.3g}).", ""]
    for lab, its, ho in cells:
        d = full["cells"][lab]["damage"]
        L.append(f"- {lab}: typed breaks by cure type {d['typed_breaks_by_cure_type']}; with prefill "
                 f"{d['typed_breaks_with_prefill']}; how {d['typed_breaks_how']}; pass-1 was probe-supported in "
                 f"{d['probe_supported_pass1_among_typed_breaks']} of them")
    L += ["", "## 3. Break-even rule per retry arm (sign prediction)", "",
          "R and D come from one half of the flagged questions, the sign of the gain is predicted "
          "on the other half (200 random splits). Held-out: generic arm predicted from the held-out store.", "",
          "| cell | arm | test R / D | break-even precision | detector precision | net (95% CI) | split-half sign accuracy | held-out prediction |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for lab, its, ho in cells:
        rg = regime(its, ho)
        full["cells"][lab]["regime"] = rg
        for arm, v in rg.items():
            t = v["test"]
            hp = v.get("heldout_prediction")
            hp = f"{hp} ({'right' if v.get('heldout_prediction_correct') else 'wrong' if v.get('heldout_prediction_correct') is False else 'net 0'})" if hp else "-"
            L.append(f"| {lab} | {arm} | {_fmt(t['R'], 1)} / {_fmt(t['D'], 1)} (n {t['n_wrong_flagged']}/{t['n_right_flagged']}) | "
                     f"{_fmt(t['breakeven_precision'], 1)} | {_fmt(t['precision'], 1)} | {v['observed']['net']:+d} {v['observed']['ci95']} | "
                     f"{_fmt(v['split_half_sign_accuracy'], 1)} (n {v['split_half_n']}) | {hp} |")
    L += ["", "## 4. Feedback placebo (every question retried under each arm)", ""]
    any_p = False
    for lab, its, ho in cells:
        pl = placebo(its)
        if not pl:
            continue
        any_p = True
        full["cells"][lab]["placebo"] = pl
        L += [f"**{lab}** ({pl['n']} questions)", "",
              "| retry | broke correct answers | fixed wrong answers |", "| --- | --- | --- |"]
        for name, v in pl["arms"].items():
            L.append(f"| {name} | {v['broke']}/{v['of_correct']} ({v['broke'] / max(v['of_correct'], 1):.1%}) | "
                     f"{v['fixed']}/{v['of_wrong']} ({v['fixed'] / max(v['of_wrong'], 1):.1%}) |")
        L.append("")
        for k, v in pl["pairs"].items():
            L.append(f"- {k}: {v['extra_breaks']} extra breaks vs {v['fewer_breaks']} fewer (exact p = {v['p']:.3g})")
        L.append("")
    if not any_p:
        L.append("No placebo.jsonl in any store yet (run the placebo notebook).")
    L += ["", "## 1. Per-question retry rule vs one global threshold (generic retry)", "",
          "| cell | n | per-question rule: retried / net | global threshold: retried / net | difference (95% CI) | ceiling |",
          "| --- | --- | --- | --- | --- | --- |"]
    try:
        up = uplift(cells, key="cg")
        full["uplift"] = up
        for lab, v in up.items():
            if lab.startswith("_"):
                continue
            L.append(f"| {lab} | {v['n']} | {v['per_question_rule']['retried']} / {v['per_question_rule']['net']:+d} | "
                     f"{v['global_threshold']['retried']} / {v['global_threshold']['net']:+d} | "
                     f"{v['difference']['net']:+d} {v['difference']['ci95']} | {v['oracle_ceiling']} |")
        L += ["", up["_note"]]
    except Exception as e:                       # never lose the other tables
        L.append(f"uplift failed: {type(e).__name__}: {e}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "v2_report.md").write_text("\n".join(L) + "\n")
    (out / "v2_report.json").write_text(json.dumps(full, indent=2, default=str))
    print("\n".join(L))
    print(f"\n  -> {out}/v2_report.md")


def main():
    ap = argparse.ArgumentParser(description="paper-v2 analyses (CPU)")
    ap.add_argument("--cell", action="append", required=True,
                    help="LABEL=TEST_STORE,GOLD_JSONL[,HELDOUT_STORE] (repeatable)")
    ap.add_argument("--out", default="nm_reports/v2")
    report(ap.parse_args())


if __name__ == "__main__":
    main()
