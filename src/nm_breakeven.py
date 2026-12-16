"""
nm_breakeven.py -- the break-even rule as a PREDICTION, made on held-out data and
checked on test. CPU only.

The expected change in correct answers from retrying what a detector flags at
threshold t, over N questions with error rate b, is

    Delta(t) = N [ b TPR(t) R  -  (1-b) FPR(t) D ]

R = share of flagged WRONG answers the retry repairs, D = share of flagged RIGHT
answers it breaks. Retrying pays iff precision > D/(R+D); Delta(t) peaks where the
ROC slope equals (1-b) D / (b R); the gap to the ideal N b splits into a repair
loss N b (1-R) and a detection loss N b R - Delta(t*).

    predict  held-out store (scored, with the generic retry of EVERY row)
             -> prediction.json: t*, predicted Delta at t* and at the shipped
                threshold with 95% PREDICTIVE intervals (held-out bootstrap +
                test sampling), and the predicted regime
    check    prediction.json + test store + gold -> P1..P3 pass/fail, observed
             Delta at every threshold (from the generic retry of every row)
    cells    several check reports -> one table and P4 (does AUROC order the
             cells by gain? does the rule?)

The held-out run is on the train split (gold known, opened only to score); the
test run is gold-free and scored here from --gold-jsonl or the HF split.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


# --------------------------------------------------------------------------- data
def _jsonl(p):
    p = Path(p)
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def _gold(path, split):
    import kaggle_run as K
    if path:
        return {d["question"]: d for d in _jsonl(path)}
    return {p["question"]: p for p in K._load_split(split, None)}


def items(store, gold=None):
    """One dict per question: p (p_wrong), wrong (pass-1), flagged, shipped
    (retry correct, flagged only), generic (generic-retry correct, every row)."""
    import kaggle_run as K
    store = Path(store)
    rows = _jsonl(store / "results.jsonl")
    gen = {d["id"]: d for d in _jsonl(store / "baselines.jsonl") if d.get("arm") == "generic"}
    out = []
    for r in rows:
        if "p_wrong" not in r:
            continue
        g = None
        if "correct" in r:
            g = {"answer": r.get("gold_solution"), "gold_answer": r.get("gold_answer")}
        elif gold is not None:
            g = gold.get(r["question"])
        if g is None or g.get("gold_answer") is None:
            continue

        def ok(trace):
            return bool(K.score_trace(r["question"], trace or "", g["answer"], g["gold_answer"])[0].correct)
        c1 = r["correct"] if "correct" in r else ok(r["trace"])
        it = {"id": r["id"], "p": float(r["p_wrong"]), "wrong": not c1,
              "flagged": bool(r.get("flagged"))}
        if r.get("retry_trace"):
            it["shipped"] = r["retry_correct"] if "retry_correct" in r else ok(r["retry_trace"])
        if r["id"] in gen:
            it["generic"] = ok(gen[r["id"]].get("trace"))
        out.append(it)
    return out


# --------------------------------------------------------------------- statistics
def rates(its, key, t):
    """b, TPR, FPR at threshold t; R, D of retry `key` on the rows that have it."""
    n = len(its)
    W = [i for i in its if i["wrong"]]
    C = [i for i in its if not i["wrong"]]
    b = len(W) / max(n, 1)
    tpr = sum(i["p"] >= t for i in W) / max(len(W), 1)
    fpr = sum(i["p"] >= t for i in C) / max(len(C), 1)
    if key == "shipped":     # the retry the pipeline actually runs: flagged rows only
        rw = [i[key] for i in W if key in i]
        rc = [i[key] for i in C if key in i]
    else:                    # generic: every row; R, D among rows above t
        rw = [i[key] for i in W if key in i and i["p"] >= t] or [i[key] for i in W if key in i]
        rc = [i[key] for i in C if key in i and i["p"] >= t] or [i[key] for i in C if key in i]
    R = sum(rw) / len(rw) if rw else float("nan")
    D = sum(not x for x in rc) / len(rc) if rc else float("nan")
    return {"b": b, "tpr": tpr, "fpr": fpr, "R": R, "D": D, "n_R": len(rw), "n_D": len(rc)}


def delta(N, r):
    return N * (r["b"] * r["tpr"] * r["R"] - (1 - r["b"]) * r["fpr"] * r["D"])


def observed(its, key, t):
    """Delta actually realised: repaired minus damaged among rows flagged at t."""
    rep = dmg = 0
    for i in its:
        if i["p"] >= t and key in i:
            rep += i["wrong"] and i[key]
            dmg += (not i["wrong"]) and (not i[key])
    return rep - dmg


def auroc(its):
    pos = [i["p"] for i in its if i["wrong"]]
    neg = [i["p"] for i in its if not i["wrong"]]
    if not pos or not neg:
        return float("nan")
    s = sum((a > c) + 0.5 * (a == c) for a in pos for c in neg)
    return s / (len(pos) * len(neg))


def grid(its):
    ps = sorted({round(i["p"], 4) for i in its})
    return [0.0] + ps + [1.01]


def _binom(rng, n, p):
    if n <= 0 or not p == p or p <= 0:
        return 0
    if p >= 1:
        return n
    return sum(rng.random() < p for _ in range(n))


def predictive(its, key, t, N, n_boot=2000, seed=0):
    """95% PREDICTIVE interval for Delta on a fresh test set of N questions:
    held-out parameters bootstrapped, then the test outcome sampled from them."""
    rng = random.Random(seed)
    sims = []
    for _ in range(n_boot):
        bs = [its[rng.randrange(len(its))] for _ in its]
        r = rates(bs, key, t)
        if r["R"] != r["R"] or r["D"] != r["D"]:
            continue
        tp = _binom(rng, N, r["b"] * r["tpr"])
        fp = _binom(rng, N, (1 - r["b"]) * r["fpr"])
        sims.append(_binom(rng, tp, r["R"]) - _binom(rng, fp, r["D"]))
    sims.sort()
    if not sims:
        return [float("nan"), float("nan")]
    return [sims[int(0.025 * len(sims))], sims[int(0.975 * len(sims)) - 1]]


def regime(N, r, d):
    repair_loss = N * r["b"] * (1 - r["R"])
    detection_loss = N * r["b"] * r["R"] - d
    return {"ceiling": N * r["b"], "repair_loss": repair_loss, "detection_loss": detection_loss,
            "regime": "repair-limited" if repair_loss >= detection_loss else "detection-limited"}


# ------------------------------------------------------------------------ commands
def predict(a):
    its = items(a.heldout, _gold(a.gold_jsonl, "train") if a.gold_jsonl else None)
    if len(its) < 30:
        raise SystemExit(f"held-out store has {len(its)} scored rows -- too few to predict")
    have_generic = sum("generic" in i for i in its) >= 0.9 * len(its)
    sweep_key = "generic" if have_generic else "shipped"
    N = a.n_test
    best = None
    curve = []
    for t in grid(its):
        r = rates(its, sweep_key, t)
        if r["R"] != r["R"]:
            continue
        d = delta(N, r)
        curve.append({"t": t, "delta": d, **r})
        if best is None or d > best[0]:
            best = (d, t, r)
    d_star, t_star, r_star = best
    shipped_t = a.shipped_threshold
    if shipped_t is None:       # the threshold the held-out run itself used
        ts = sorted(float(r["threshold"]) for r in _jsonl(Path(a.heldout) / "results.jsonl")
                    if r.get("threshold") is not None)
        shipped_t = ts[len(ts) // 2] if ts else None
    pred = {
        "heldout": str(a.heldout), "n_heldout": len(its), "n_test": N,
        "auroc_heldout": auroc(its), "sweep_retry": sweep_key,
        "t_star": t_star, "rates_at_t_star": r_star,
        "delta_t_star": d_star, "delta_t_star_pi95": predictive(its, sweep_key, t_star, N),
        "breakeven_precision": (r_star["D"] / (r_star["R"] + r_star["D"])
                                if r_star["R"] + r_star["D"] > 0 else None),
        "roc_slope_rule": ((1 - r_star["b"]) * r_star["D"] / (r_star["b"] * r_star["R"])
                           if r_star["b"] * r_star["R"] > 0 else None),
        **{"regime_" + k: v for k, v in regime(N, r_star, d_star).items()},
    }
    if shipped_t is not None and any("shipped" in i for i in its):
        rs = rates(its, "shipped", shipped_t)
        pred.update(shipped_threshold=shipped_t, rates_shipped=rs, delta_shipped=delta(N, rs),
                    delta_shipped_pi95=predictive(its, "shipped", shipped_t, N))
    if sweep_key == "shipped" and "rates_shipped" in pred:
        pred.update({"regime_" + k: v for k, v in
                     regime(N, pred["rates_shipped"], pred["delta_shipped"]).items()})
    pred["curve"] = curve[:: max(1, len(curve) // 60)]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(pred, indent=2))
    print(f"  held-out n={len(its)} b={r_star['b']:.1%} AUROC={pred['auroc_heldout']:.3f}")
    print(f"  t*={t_star:.3f}: predicted Delta on {N} test questions {d_star:+.1f} "
          f"PI95 {pred['delta_t_star_pi95']} | R={r_star['R']:.1%} D={r_star['D']:.1%} "
          f"| regime {pred['regime_regime']}")
    if "delta_shipped" in pred:
        print(f"  shipped t={shipped_t:.3f}: predicted Delta {pred['delta_shipped']:+.1f} "
              f"PI95 {pred['delta_shipped_pi95']}")
    print(f"  -> {a.out}")


def check(a):
    pred = json.load(open(a.prediction))
    its = items(a.test, _gold(a.gold_jsonl, "test"))
    N = len(its)
    key = pred["sweep_retry"]
    out = {"label": a.label, "n_test": N, "auroc_test": auroc(its),
           "b_test": sum(i["wrong"] for i in its) / max(N, 1), "prediction": a.prediction}
    # P1 -- shipped threshold (the run as it happened), and t*
    if "delta_shipped" in pred and any("shipped" in i for i in its):
        t = pred["shipped_threshold"]
        ts = sorted(float(r["threshold"]) for r in _jsonl(Path(a.test) / "results.jsonl")
                    if r.get("threshold") is not None)
        if ts and abs(ts[len(ts) // 2] - t) > 1e-6:
            print(f"  !! the test ran at threshold {ts[len(ts) // 2]:.3f}, the prediction "
                  f"was made for {t:.3f}: P1_shipped compares different policies")
        obs = observed(its, "shipped", t)
        lo, hi = pred["delta_shipped_pi95"]
        out["P1_shipped"] = {"t": t, "predicted": pred["delta_shipped"], "pi95": [lo, hi],
                             "observed": obs, "pass": lo <= obs <= hi}
    if key == "shipped" and "P1_shipped" in out:
        # no retry of EVERY row (no generic baseline): only the threshold the test
        # actually ran at can be checked; the regime is read there
        t = out["P1_shipped"]["t"]
        r = rates(its, "shipped", t)
        reg = regime(N, r, out["P1_shipped"]["observed"]) if r["R"] == r["R"] else {"regime": None}
        out["P3"] = {"predicted": pred["regime_regime"], "observed": reg.get("regime"),
                     "test": reg, "pass": reg.get("regime") == pred["regime_regime"]}
    elif any(key in i for i in its):
        t = pred["t_star"]
        obs = observed(its, key, t)
        lo, hi = pred["delta_t_star_pi95"]
        out["P1_t_star"] = {"t": t, "predicted": pred["delta_t_star"], "pi95": [lo, hi],
                            "observed": obs, "pass": lo <= obs <= hi}
        # P2 -- is t* as good as the best threshold chosen ON test (within noise)?
        sweep = [(observed(its, key, tt), tt) for tt in grid(its)]
        best_obs, best_t = max(sweep)
        out["P2"] = {"t_star": t, "gain_at_t_star": obs, "best_test_t": best_t,
                     "best_test_gain": best_obs,
                     "pass": best_obs - obs <= max(2.0, 0.25 * abs(best_obs))}
        # P3 -- regime on test at t*, with test R measured on all rows above t*
        r = rates(its, key, t)
        reg = regime(N, r, obs) if r["R"] == r["R"] else {"regime": None}
        out["P3"] = {"predicted": pred["regime_regime"], "observed": reg.get("regime"),
                     "test": reg, "pass": reg.get("regime") == pred["regime_regime"]}
        out["observed_curve"] = [{"t": tt, "delta": d} for d, tt in sorted(sweep, key=lambda x: x[1])][:: max(1, len(sweep) // 60)]
    Path(a.out).write_text(json.dumps(out, indent=2))
    for k in ("P1_shipped", "P1_t_star", "P2", "P3"):
        if k in out:
            v = {kk: vv for kk, vv in out[k].items() if kk != "test"}
            print(f"  {k:<11} {'PASS' if out[k]['pass'] else 'FAIL'}  {v}")
    print(f"  -> {a.out}")


def cells(a):
    reps = [json.load(open(p)) for p in a.reports]
    L = ["| cell | n | error rate | AUROC | predicted gain (PI95) | observed gain | regime pred/obs | P1 | P2 | P3 |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in reps:
        p1 = r.get("P1_t_star") or r.get("P1_shipped") or {}
        pf = lambda d: "-" if not d else ("pass" if d.get("pass") else "FAIL")
        L.append(f"| {r['label']} | {r['n_test']} | {r['b_test']:.1%} | {r['auroc_test']:.3f} | "
                 f"{p1.get('predicted', float('nan')):+.1f} ({p1.get('pi95')}) | {p1.get('observed')} | "
                 f"{(r.get('P3') or {}).get('predicted')} / {(r.get('P3') or {}).get('observed')} | "
                 f"{pf(p1)} | {pf(r.get('P2'))} | {pf(r.get('P3'))} |")
    # P4: does AUROC order the cells by realised gain? does the rule's prediction?
    def ranks(xs):
        o = sorted(range(len(xs)), key=lambda i: xs[i])
        r = [0] * len(xs)
        for k, i in enumerate(o):
            r[i] = k
        return r
    if len(reps) >= 3:
        obs = [((r.get("P1_t_star") or r.get("P1_shipped") or {}).get("observed") or 0) / r["n_test"] for r in reps]
        prd = [((r.get("P1_t_star") or r.get("P1_shipped") or {}).get("predicted") or 0) / r["n_test"] for r in reps]
        au = [r["auroc_test"] for r in reps]
        L.append("")
        L.append(f"P4: rank by observed gain {ranks(obs)} | by AUROC {ranks(au)} | by the rule's prediction {ranks(prd)}")
    md = "\n".join(L)
    Path(a.out).write_text(md + "\n")
    print(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--heldout", required=True)
    p.add_argument("--n-test", type=int, default=400)
    p.add_argument("--shipped-threshold", type=float, default=None)
    p.add_argument("--gold-jsonl", default=None)
    p.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("--prediction", required=True)
    c.add_argument("--test", required=True)
    c.add_argument("--gold-jsonl", default=None)
    c.add_argument("--label", default="cell")
    c.add_argument("--out", required=True)
    s = sub.add_parser("cells")
    s.add_argument("--reports", nargs="+", required=True)
    s.add_argument("--out", required=True)
    for q in (p, c, s):
        q.add_argument("--model", default=None, help="ignored (nm_patch adds it)")
    a = ap.parse_args()
    {"predict": predict, "check": check, "cells": cells}[a.cmd](a)


if __name__ == "__main__":
    main()
