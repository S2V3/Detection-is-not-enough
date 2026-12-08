"""
score_mpv.py -- the ONLY place gold is opened for MPV, once, at the end.

Reads a finished store (pass-1 + retry traces) and its mpv_probes.jsonl, then
reports, on the same questions, paired:

    pass 1                    the model's first answer
    REPLACE                   flagged -> retry            (what stage 3 shipped)
    SELECT symbolic           selector.symbolic over {pass-1, retry}   (fade_selector)
    SELECT MPV                metamorphic selection over {pass-1, retry}
    SELECT MPV + backsub      ... plus the back-substituted probe programs

and, for detection:

    MPV wrongness of pass-1   1 - consistency, AUROC against gold, by failure type
    p_wrong (CTC)             the shipped detector on the same rows
    blend                     and whether adding MPV moves it

Nothing here influences generation.  Run it after run_mpv.py.

[FIX 2026-12] Changes, all in REPORTING (no policy changed):
  * SUPPORT is defined the paper's way -- at least one probe ANSWER matches the
    trace program's prediction (mpv.verdict). The old table used
    detection_score < 1, which also counted structure-only matches; that number
    is still written, as support_precision_legacy, for comparison.
  * computed, not hard-coded: detector flag rate by true failure type (replaces
    the "12%/28%" string), the model's accuracy on Q' (via ctc.perturbed_gold,
    SCORING ONLY), and the test type-head accuracy.
  * --exemplar-mode picks which probe answers to score when run_mpv.py was run
    with --exemplar-mode both; records without the field count as "natural".
  * mpv_per_question.jsonl now also carries true_type, flagged and verdict, so
    check_paper_numbers.py can recompute the by-type tables without gold.

USAGE
    python score_mpv.py --store stores/store_ctctest_audit2_a1 --split test
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import mpv
import ctc as CTC
import selector as SEL
from stats import mcnemar, wilson_ci
from extraction import extract_final_answer


def _auroc(scores, labels):
    """labels 1 = wrong. Rank-based, ties at 0.5. None if one class."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    tot = 0.0
    for p in pos:
        for n in neg:
            tot += 1.0 if p > n else (0.5 if p == n else 0.0)
    return tot / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--probes", default=None, help="default <store>/mpv_probes.jsonl")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=None, help="default <store>/mpv_report.json")
    ap.add_argument("--min-probes", type=int, default=1)
    ap.add_argument("--ctc", default=None,
                    help="ctc2.joblib. REQUIRED for a fair baseline: selector.symbolic's "
                         "published 29.0%% result uses a detector tier, and omitting it "
                         "handicaps the baseline MPV is being compared against.")
    ap.add_argument("--exemplar-mode", default="natural",
                    choices=["natural", "pinned"],
                    help="which probe answers to score (see run_mpv.py --exemplar-mode)")
    ap.add_argument("--gold-jsonl", default=None,
                    help="offline gold: rows {question, answer(annotated), gold_answer}; "
                         "default loads the GSM8K split from HF")
    a = ap.parse_args()

    import kaggle_run as K
    K.SPLIT_TAG = a.split

    # [FAIRNESS] Both selectors must see the SAME detector. selector.symbolic's
    # cascade ends in a p_wrong tier (measured 54.8% on discordant pairs); running
    # it with detector=None silently removes that tier and makes the baseline
    # weaker than the one already published, which would flatter MPV.
    detector = None
    if a.ctc:
        import joblib
        detector = joblib.load(a.ctc)
        print(f"  detector: {type(detector).__name__} from {a.ctc} "
              "(shared by select_symbolic and select_mpv)")
    else:
        print("  !! no --ctc: select_symbolic loses its detector tier and is WEAKER\n"
              "     than the published 29.0% baseline. Pass --ctc for the fair comparison.")
    root = Path(a.store)
    rows = [json.loads(l) for l in open(root / "results.jsonl") if l.strip()]
    leak = [k for r in rows for k in ("gold_answer", "correct", "true_type") if k in r]
    assert not leak, f"GOLD IN THE RUN OUTPUT: {set(leak)}"

    # Keyed by the PERTURBATION, so a re-run that renumbered probe_index cannot
    # create duplicates or drop one. Probes without a model answer are dropped:
    # a probe with no Q' solve carries no evidence and must not count as a trial.
    probes = defaultdict(dict)
    ppath = Path(a.probes) if a.probes else root / "mpv_probes.jsonl"
    n_raw = n_noans = 0
    if ppath.exists():
        for ln in open(ppath):
            if not ln.strip():
                continue
            d = json.loads(ln)
            if d.get("exemplar_mode", "natural") != a.exemplar_mode:
                continue
            n_raw += 1
            if d.get("model_answer") is None:
                n_noans += 1
                continue
            key = (round(float(d["target_value"]), 6), round(float(d["new_value"]), 6))
            probes[d["id"]][key] = mpv.Probe.from_dict(d)
    print(f"  {len(rows)} rows | probes for {len(probes)} questions "
          f"({sum(len(v) for v in probes.values())} usable of {n_raw} written; "
          f"{n_noans} had no extractable answer on Q')")

    if a.gold_jsonl:
        gold = {}
        for ln in open(a.gold_jsonl):
            if ln.strip():
                d = json.loads(ln); gold[d["question"]] = d
    else:
        gold = {p["question"]: p for p in K._load_split(a.split, None)}

    def correct_trace(q, trace, g):
        return bool(K.score_trace(q, trace, g["answer"], g["gold_answer"])[0].correct)

    def true_type(q, trace, g):
        comps, label, diag, _ = K.score_trace(q, trace, g["answer"], g["gold_answer"])
        if comps.correct:
            return "CORRECT"
        ft = getattr(diag, "ftype", None)
        return str(getattr(ft, "value", ft) or "UNCLASSIFIED")

    arms = {k: {} for k in ("pass1", "replace", "replace_mpv_veto", "select_symbolic",
                            "select_mpv", "select_mpv_backsub")}
    veto = Counter()
    retried = set()
    reasons = Counter(); backsub_wins = Counter(); n_backsub = 0
    det = []          # (id, mpv_score or None, p_wrong, wrong?, true type, verdict)
    per_q = []
    flag_by_type = defaultdict(lambda: [0, 0])      # true type -> [flagged, n]
    typehead = {"flagged": [0, 0], "unflagged": [0, 0]}
    qprime = Counter()                               # model accuracy on Q'
    qp_orig = [0, 0]                                 # pass-1 accuracy, same questions

    for r in rows:
        q = r["question"]; g = gold.get(q)
        if g is None:
            continue
        qid = r["id"]
        c1 = correct_trace(q, r["trace"], g)
        a1 = extract_final_answer(r["trace"])
        cands = [(r["trace"], a1, "pass1")]
        cr = None
        if r.get("retry_trace"):
            cr = correct_trace(q, r["retry_trace"], g)
            cands.append((r["retry_trace"], extract_final_answer(r["retry_trace"]), "retry"))
        pr = [probes[qid][k] for k in sorted(probes.get(qid, {}))]

        arms["pass1"][qid] = c1
        if cr is not None:
            retried.add(qid)
        arms["replace"][qid] = cr if cr is not None else c1

        # ---- MPV as a VETO on the flag ------------------------------------
        # The break-even condition says PRECISION is what decides whether a retry
        # pays (85.9% needed, 87.6% achieved -- a 1.7-point margin).  Agreement is
        # the asymmetric half of the MPV signal: a trace whose program predicted
        # the model's own answer on a perturbed question is unusually likely to be
        # right, so retrying it is unusually likely to do damage.  This arm keeps
        # stage 3 exactly as it is and only CANCELS the retry on supported traces.
        supported1 = False
        if pr:
            s1 = mpv.score_candidates(q, [(r["trace"], a1, "pass1")], pr)[0]
            supported1 = s1.n_agree > 0
        if cr is not None and supported1:
            arms["replace_mpv_veto"][qid] = c1          # retry cancelled
            veto[("cancelled", c1)] += 1
        else:
            arms["replace_mpv_veto"][qid] = cr if cr is not None else c1
            if cr is not None:
                veto[("kept", c1)] += 1

        # symbolic selector (the fade_selector baseline), same candidates
        i_sym, _ = SEL.symbolic([(t, a_) for t, a_, _ in cands], question=q,
                                detector=detector)
        arms["select_symbolic"][qid] = [c1, cr][i_sym] if cr is not None else c1

        # MPV without back-substitution
        i_m, why_m, _ = mpv.select(q, cands, pr, detector=detector,
                                   use_backsub=False, min_probes=a.min_probes)
        arms["select_mpv"][qid] = [c1, cr][i_m] if cr is not None else c1

        # MPV with back-substitution
        i_b, why_b, scores = mpv.select(q, cands, pr, detector=detector,
                                        use_backsub=True, min_probes=a.min_probes)
        if i_b < len(cands):
            cb = [c1, cr][i_b] if cr is not None else c1
        else:
            cb = mpv._close(scores[i_b].answer, g["gold_answer"]) if scores[i_b].answer is not None else False
            n_backsub += 1; backsub_wins[cb] += 1
        arms["select_mpv_backsub"][qid] = cb
        reasons[why_b] += 1

        # detection on the pass-1 trace
        ms = mpv.detection_score(q, r["trace"], a1, pr) if pr else None
        vd = mpv.verdict(q, r["trace"], a1, pr) if pr else None
        tt = str(true_type(q, r["trace"], g))
        det.append((qid, ms, r.get("p_wrong"), 0 if c1 else 1, tt, vd))
        # [FIX 2026-12] computed diagnostics (scoring only; gold is open here)
        flag_by_type[tt][1] += 1
        flag_by_type[tt][0] += bool(r.get("flagged"))
        if tt != "CORRECT" and r.get("predicted_type"):
            th = typehead["flagged" if r.get("flagged") else "unflagged"]
            th[1] += 1; th[0] += (r["predicted_type"] == tt)
        if pr:
            qp_orig[1] += 1; qp_orig[0] += bool(c1)
        for pb in pr:
            pg = CTC.perturbed_gold(g["answer"], pb.target_value, pb.new_value)
            if pg is None or pb.model_answer is None:
                qprime["no_gold"] += 1
                continue
            qprime["n"] += 1
            qprime["right"] += bool(mpv._close(pb.model_answer, pg))
        per_q.append({"id": qid, "pass1": c1, "retry": cr, "select": cb,
                      "reason": why_b, "n_probes": len(pr),
                      "chosen": scores[i_b].origin if scores else "pass1",
                      "true_type": tt, "flagged": bool(r.get("flagged")),
                      "predicted_type": r.get("predicted_type"),
                      "verdict": vd})

    n = len(arms["pass1"])
    print(f"\n  paired on {n} questions\n")
    base = arms["pass1"]
    rep = {}
    for k, v in arms.items():
        acc = sum(v.values()) / n
        mc = mcnemar(base, v)
        mr = mcnemar(arms["replace"], v)
        lo, hi = wilson_ci(sum(v.values()), n)
        print(f"  {k:<20} {sum(v.values()):>5}/{n} = {acc:6.1%}  [{lo:.1%},{hi:.1%}]"
              f"   vs pass1: +{mc['n01']} -{mc['n10']} p={mc['p']:.4f}"
              f"   vs REPLACE: +{mr['n01']} -{mr['n10']} p={mr['p']:.4f}")
        rep[k] = {"correct": sum(v.values()), "n": n, "acc": acc,
                  "vs_pass1": mc, "vs_replace": mr}
    print(f"\n  MPV VETO on the flag: cancelled {veto[('cancelled', True)] + veto[('cancelled', False)]} retries"
          f"  (pass-1 was CORRECT in {veto[('cancelled', True)]} of them -- damage avoided;"
          f" WRONG in {veto[('cancelled', False)]} -- a recovery possibly forgone)")
    rep["veto"] = {"cancelled_pass1_correct": veto[("cancelled", True)],
                   "cancelled_pass1_wrong": veto[("cancelled", False)],
                   "kept_pass1_correct": veto[("kept", True)],
                   "kept_pass1_wrong": veto[("kept", False)]}
    _tp = veto[("kept", False)]; _fp = veto[("kept", True)]
    if _tp + _fp:
        # [FIX 2026-12] compare with the break-even computed from THIS run's
        # repair/damage rates, not with numbers typed in from an earlier run.
        _flag = [(arms["pass1"][i], arms["replace"][i]) for i in arms["pass1"]
                 if i in retried]
        _w = [c for p_, c in _flag if not p_]; _c = [c for p_, c in _flag if p_]
        _R = sum(_w) / max(len(_w), 1); _D = sum(1 for c in _c if not c) / max(len(_c), 1)
        _pistar = _D / (_R + _D) if (_R + _D) else float("nan")
        print(f"  precision after veto: {_tp}/{_tp+_fp} = {_tp/(_tp+_fp):.1%}"
              f"   (precision before {len(_w)/max(len(_flag),1):.1%};"
              f" R {_R:.1%}, D {_D:.1%}, break-even {_pistar:.1%})")
        rep["veto"]["break_even"] = {"R": _R, "D": _D, "pi_star": _pistar,
                                     "precision_before": len(_w) / max(len(_flag), 1)}
        rep["veto"]["precision_after"] = _tp / (_tp + _fp)
    print(f"\n  selection reasons: {dict(reasons)}")
    print(f"  back-substituted candidate chosen {n_backsub} times: "
          f"right {backsub_wins[True]}  wrong {backsub_wins[False]}")

    # ---- SUPPORT PRECISION -------------------------------------------------
    # AUROC summarises the whole ranking, but the MPV signal is ASYMMETRIC: an
    # agreement is strong evidence, a refutation is weak (the model is only ~28%
    # accurate on Q' too, so correct traces are routinely refuted). The number that
    # reflects what the signal actually provides is: among pass-1 traces whose
    # program predicted at least one probe answer, what fraction are correct --
    # against the base rate.
    # [FIX 2026-12] answer-only support (the paper's definition) ...
    sup = Counter()
    for qid, ms, pw, y, t, vd in det:
        if vd is None:
            continue
        sup[(vd == "support", y == 0)] += 1       # (supported?, correct?)
    n_sup = sup[(True, True)] + sup[(True, False)]
    n_ref = sup[(False, True)] + sup[(False, False)]
    base = (sup[(True, True)] + sup[(False, True)]) / max(n_sup + n_ref, 1)
    print(f"\n  SUPPORT PRECISION on pass-1 traces  (support = a probe ANSWER matched)")
    print(f"    supported                     {sup[(True, True)]:>4}/{n_sup:<4} correct = "
          f"{sup[(True, True)]/max(n_sup,1):.1%}")
    print(f"    refuted                       {sup[(False, True)]:>4}/{n_ref:<4} correct = "
          f"{sup[(False, True)]/max(n_ref,1):.1%}")
    print(f"    base rate among testable                    = {base:.1%}"
          f"   -> lift {sup[(True, True)]/max(n_sup,1)/max(base,1e-9):.2f}x")
    w_s, w_r = n_sup - sup[(True, True)], n_ref - sup[(False, True)]
    odds = ((sup[(True, True)] * w_r) / (w_s * sup[(False, True)])
            if w_s and sup[(False, True)] else None)
    try:
        from scipy.stats import fisher_exact
        fp_ = float(fisher_exact([[sup[(True, True)], w_s], [sup[(False, True)], w_r]])[1])
    except Exception:
        fp_ = None
    if odds:
        print(f"    odds ratio {odds:.2f}" + (f"   Fisher p {fp_:.2g}" if fp_ is not None else ""))
    rep["support_definition"] = "answer match on >= 1 probe (mpv.verdict)"
    rep["support_precision"] = {
        "supported_n": n_sup, "supported_correct": sup[(True, True)],
        "refuted_n": n_ref, "refuted_correct": sup[(False, True)], "base_rate": base,
        "odds_ratio": odds, "fisher_p": fp_}
    # ... and the OLD definition (detection_score < 1: structure-only matches
    # counted as support), kept only so the change is visible.
    leg = Counter()
    for qid, ms, pw, y, t, vd in det:
        if ms is not None:
            leg[(ms < 1.0, y == 0)] += 1
    rep["support_precision_legacy"] = {
        "definition": "detection_score < 1 (answer OR program-structure match)",
        "supported_n": leg[(True, True)] + leg[(True, False)],
        "supported_correct": leg[(True, True)],
        "refuted_n": leg[(False, True)] + leg[(False, False)],
        "refuted_correct": leg[(False, True)]}
    print(f"    (old definition, structure-only matches counted as support: "
          f"{rep['support_precision_legacy']['supported_correct']}/"
          f"{rep['support_precision_legacy']['supported_n']} supported correct)")

    # ---- detection ---------------------------------------------------------
    have = [(s, pw, y, t, vd) for _, s, pw, y, t, vd in det if s is not None and pw is not None]
    print(f"\n  DETECTION on pass-1 traces  (MPV applicable on {len(have)}/{len(det)} = "
          f"{len(have)/max(len(det),1):.1%}; the rest abstain)")
    if have:
        au_m = _auroc([s for s, _, _, _, _ in have], [y for _, _, y, _, _ in have])
        au_p = _auroc([pw for _, pw, _, _, _ in have], [y for _, _, y, _, _ in have])
        best = None
        for w in (0.25, 0.5, 0.75):
            au_b = _auroc([w * s + (1 - w) * pw for s, pw, _, _, _ in have],
                          [y for _, _, y, _, _ in have])
            if best is None or au_b > best[1]:
                best = (w, au_b)
        print(f"    AUROC  MPV alone {au_m:.3f}   p_wrong alone {au_p:.3f}   "
              f"blend(w={best[0]}) {best[1]:.3f}")
        rep["detection"] = {"n": len(have), "auroc_mpv": au_m, "auroc_pwrong": au_p,
                            "auroc_blend": best[1], "blend_w": best[0]}
        # by true failure type: share of traces the probe REFUTES (no answer match)
        print("    refuted (no probe answer matched) by TRUE failure type:")
        by = defaultdict(lambda: [0, 0])
        for s, _, y, t, vd in have:
            if vd is None:
                continue
            by[t][1] += 1; by[t][0] += (vd == "refute")
        rep["refuted_by_type"] = {}
        for t, (k, m) in sorted(by.items(), key=lambda x: -x[1][1]):
            print(f"      {t:<12} {k:>4}/{m:<4} = {k/m:6.1%}")
            rep["refuted_by_type"][t] = {"refuted": k, "n": m}
        print("    (CORRECT row = false-refutation rate; lower is better.)")

    # ---- [FIX 2026-12] computed diagnostics, replacing hard-coded figures ----
    print("\n  STATIC DETECTOR flag rate by TRUE failure type (all rows, cut as run):")
    rep["detector_flag_rate_by_type"] = {}
    for t, (k, m) in sorted(flag_by_type.items(), key=lambda x: -x[1][1]):
        print(f"      {t:<12} {k:>4}/{m:<4} = {k/max(m,1):6.1%}")
        rep["detector_flag_rate_by_type"][t] = {"flagged": k, "n": m}
    fl, nf = typehead["flagged"], typehead["unflagged"]
    allk, alln = fl[0] + nf[0], fl[1] + nf[1]
    print(f"\n  TYPE HEAD on this split: {allk}/{alln} = {allk/max(alln,1):.3f} of wrong traces;"
          f"  {fl[0]}/{fl[1]} = {fl[0]/max(fl[1],1):.3f} of flagged wrong traces")
    rep["type_head_accuracy"] = {"all_wrong": allk / max(alln, 1), "n_wrong": alln,
                                 "flagged_wrong": fl[0] / max(fl[1], 1), "n_flagged_wrong": fl[1]}
    if qprime["n"]:
        qa = qprime["right"] / qprime["n"]
        oa = qp_orig[0] / max(qp_orig[1], 1)
        print(f"\n  MODEL ACCURACY ON Q' (ctc.perturbed_gold, scoring only): "
              f"{qprime['right']}/{qprime['n']} = {qa:.1%}  "
              f"[{qprime['no_gold']} probes without a computable perturbed answer]")
        print(f"  pass-1 accuracy on the same probed questions: "
              f"{qp_orig[0]}/{qp_orig[1]} = {oa:.1%}")
        rep["qprime_accuracy"] = {"right": qprime["right"], "n": qprime["n"],
                                  "acc": qa, "no_gold": qprime["no_gold"],
                                  "pass1_acc_same_questions": oa}

    out = Path(a.out) if a.out else root / "mpv_report.json"
    rep["reasons"] = dict(reasons)
    rep["backsub"] = {"chosen": n_backsub, "right": backsub_wins[True], "wrong": backsub_wins[False]}
    json.dump(rep, open(out, "w"), indent=2)
    with open(root / "mpv_per_question.jsonl", "w") as f:
        for d in per_q:
            f.write(json.dumps(d) + "\n")
    print(f"\n  -> {out}")


if __name__ == "__main__":
    main()
