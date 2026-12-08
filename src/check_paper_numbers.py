"""
check_paper_numbers.py -- recompute the headline numbers of the paper from the
stored test outputs in results/paper_v1/. CPU only, no model, no GSM8K download.

    cd src
    python check_paper_numbers.py                       # default: ../results/paper_v1
    python check_paper_numbers.py --paper-dir <dir>

What it checks, and where each number appears in the paper
-----------------------------------------------------------
  1. probe verdicts on the 847 testable traces           Table "probe verdicts"
  2. refutation rate by failure type                     Figure "per-type detection"
  3. end-to-end accuracy of every policy (McNemar)       Table "all policies"
  4. flag precision, repair rate R, damage rate D,
     break-even precision D/(R+D) and the net change     Section "accounting identity"
  5. detection AUROC of p_wrong, the probe, and their
     blend over a grid of weights                        Section "support and refutation"
  6. the training-split calibration table                Appendix "detector calibration"

Correctness labels come from mpv_per_question.jsonl, which score_mpv.py wrote
after opening the reference answers once, at the end of the run.

[FIX 2026-12] What is RECOMPUTED and what is READ is now printed on every line.
  * Section 1 is recomputed from the raw probes (mpv.verdict, answer-only support,
    the paper's definition) and also shows the old structure-credit definition.
  * Sections 2 and 7 are recomputed from mpv_per_question.jsonl when it carries
    true_type (score_mpv.py writes it since the fix); otherwise they are read from
    mpv_report.json and say so.
  * Section 3 recomputes pass-1, replace and select (metamorphic + back-sub) from
    mpv_per_question.jsonl; the other arms need the detector and are read.
  * Section 6 uses the calibration table the detector shipped (ctc2_report.json,
    budget_precision) when present; otherwise the rows recorded in
    run_ctc_validate.py (audit D67), labelled as recorded constants.
  * Section 7 is new: detector flag rate by type, test type-head accuracy, and the
    model's accuracy on Q', all from the scored outputs, never typed in.
To recompute EVERYTHING from the traces, run score_mpv.py on a copy of
results/paper_v1/test first (needs the GSM8K test split and ctc2.joblib).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def auroc(scores, labels):
    """labels: 1 = wrong. Rank-based with tie correction (same as blend_check.py)."""
    pairs = sorted(zip(scores, labels))
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    ranks = [0.0] * len(pairs)
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2.0 + 1.0
        i = j + 1
    s_pos = sum(r for r, (_, y) in zip(ranks, pairs) if y == 1)
    return (s_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper-dir", default=str(HERE.parent / "results" / "paper_v1"))
    ap.add_argument("--train-R", type=float, default=0.161,
                    help="repair rate for the calibration table. 0.161 is the prior "
                         "recorded in run_ctc_validate.py (172/1068, an earlier run); "
                         "the d63 training run itself repaired 198/1068 = 0.185")
    ap.add_argument("--train-D", type=float, default=0.765,
                    help="damage rate prior (114/149 'polish' retries, pre-audit run)")
    ap.add_argument("--skip-blend", action="store_true",
                    help="skip the AUROC grid (it re-executes every trace program, ~1-2 min)")
    a = ap.parse_args()
    test = Path(a.paper_dir) / "test"
    rep = json.load(open(test / "mpv_report.json"))
    pq = {d["id"]: d for d in jsonl(test / "mpv_per_question.jsonl")}
    rows = jsonl(test / "results.jsonl")

    probe_rows = jsonl(test / "mpv_probes.jsonl")
    print("=" * 72)
    print(f"  Probe coverage: {len(probe_rows)} probes over "
          f"{len({d['id'] for d in probe_rows})} of {len(rows)} test questions")
    rs = rep.get("reasons", {})
    print(f"  Questions decided by probe evidence: {rs.get('metamorphic', 0) + rs.get('program', 0)}")
    import sys
    sys.path.insert(0, str(HERE))
    import mpv
    from extraction import extract_final_answer
    probes = defaultdict(dict)
    for d in probe_rows:
        if d.get("model_answer") is None or d.get("exemplar_mode", "natural") != "natural":
            continue
        key = (round(float(d["target_value"]), 6), round(float(d["new_value"]), 6))
        probes[d["id"]][key] = mpv.Probe.from_dict(d)

    def _table(title, cells):
        (c_s, w_s), (c_r, w_r) = cells
        n_s, n_r = c_s + w_s, c_r + w_r
        print(f"     {title}")
        print(f"       supported {n_s:4d}  correct {c_s:4d}  P(correct) {c_s/max(n_s,1):6.1%}")
        print(f"       refuted   {n_r:4d}  correct {c_r:4d}  P(correct) {c_r/max(n_r,1):6.1%}")
        print(f"       all       {n_s+n_r:4d}  correct {c_s+c_r:4d}  base rate  "
              f"{(c_s+c_r)/max(n_s+n_r,1):6.1%}")
        if w_s and c_r:
            line = f"       odds ratio {(c_s*w_r)/(w_s*c_r):.2f}"
            try:
                from scipy.stats import fisher_exact
                line += f"   Fisher p {fisher_exact([[c_s, w_s], [c_r, w_r]])[1]:.2g}"
            except ImportError:
                pass
            n_c, n_w = c_s + c_r, w_s + w_r
            if n_w and n_c and w_s and c_r:
                line += (f"   LR+ {(c_s/n_c)/(w_s/n_w):.2f}   LR- {(w_r/n_w)/(c_r/n_c):.2f}")
            print(line)

    ans = [[0, 0], [0, 0]]; leg = [[0, 0], [0, 0]]
    verdict_of = {}
    for r in rows:
        pr = [probes[r["id"]][k] for k in sorted(probes.get(r["id"], {}))]
        if not pr:
            continue
        a1 = extract_final_answer(r["trace"])
        vd = mpv.verdict(r["question"], r["trace"], a1, pr)
        if vd is None:
            continue
        verdict_of[r["id"]] = vd
        ok = bool(pq[r["id"]]["pass1"])
        ans[0 if vd == "support" else 1][0 if ok else 1] += 1
        ms = mpv.detection_score(r["question"], r["trace"], a1, pr)
        leg[0 if ms < 1.0 else 1][0 if ok else 1] += 1
    print("\n  1. Probe verdicts on testable pass-1 traces   [RECOMPUTED from raw probes]")
    _table("support = a probe ANSWER matched the trace's program (paper definition)", ans)
    _table("old code definition: answer OR program-structure match (paper v1 table)", leg)

    has_types = all("true_type" in d for d in pq.values())
    if has_types:
        print("\n  2. Refutation rate by failure type   [RECOMPUTED, answer-only refutation]")
        by = defaultdict(lambda: [0, 0])
        for i, vd in verdict_of.items():
            t = pq[i]["true_type"]
            by[t][1] += 1; by[t][0] += (vd == "refute")
        for t, (k, m) in sorted(by.items(), key=lambda x: -x[1][1]):
            print(f"     {t:13s} {k:4d}/{m:<4d} {k/m:6.1%}")
    else:
        print("\n  2. Refutation rate by failure type   [READ from mpv_report.json -- "
              "old structure-credit definition; re-run score_mpv.py to recompute]")
        for t, d in rep["refuted_by_type"].items():
            print(f"     {t:13s} {d['refuted']:4d}/{d['n']:<4d} {d['refuted']/d['n']:6.1%}")

    print("\n  3. End-to-end accuracy, paired McNemar against pass-1")
    from stats import mcnemar
    base = {i: bool(d["pass1"]) for i, d in pq.items()}
    recomputed = {
        "pass1": base,
        "replace": {i: bool(d["retry"]) if d["retry"] is not None else bool(d["pass1"])
                    for i, d in pq.items()},
        "select_mpv_backsub": {i: bool(d["select"]) for i, d in pq.items()},
    }
    for arm in ("pass1", "replace", "replace_mpv_veto", "select_symbolic",
                "select_mpv", "select_mpv_backsub"):
        if arm in recomputed:
            v = recomputed[arm]
            c, n_ = sum(v.values()), len(v)
            p = mcnemar(base, v)["p"]
            tag = "RECOMPUTED"
        else:
            d = rep[arm]
            c, n_ = d["correct"], d["n"]
            p = d.get("vs_pass1", {}).get("p")
            tag = "read from report (needs ctc2.joblib)"
        print(f"     {arm:20s} {c:4d}/{n_}  {c/n_:7.2%}"
              + (f"   p = {p:.3f}" if arm != "pass1" else "      ") + f"   [{tag}]")

    ys_all = [0 if pq[r["id"]]["pass1"] else 1 for r in rows]
    print(f"\n  Static detector on all {len(rows)} test questions: AUROC "
          f"{auroc([float(r['p_wrong']) for r in rows], ys_all):.3f}")

    print("\n  4. Flags, repair and damage on test")
    flagged = [r for r in rows if r.get("flagged")]
    tp = [r for r in flagged if pq[r["id"]]["pass1"] is False]
    fp = [r for r in flagged if pq[r["id"]]["pass1"] is True]
    rep_ = sum(1 for r in tp if pq[r["id"]]["retry"] is True)
    dmg = sum(1 for r in fp if pq[r["id"]]["retry"] is False)
    R, D = rep_ / len(tp), dmg / len(fp)
    print(f"     flagged {len(flagged)} ({len(flagged)/len(rows):.1%}), wrong {len(tp)}, correct {len(fp)},"
          f" precision {len(tp)/len(flagged):.1%}")
    print(f"     repaired {rep_}/{len(tp)} (R = {R:.1%}), damaged {dmg}/{len(fp)} (D = {D:.1%})")
    print(f"     break-even precision D/(R+D) = {D/(R+D):.1%}; net change {rep_ - dmg:+d}")

    if not a.skip_blend:
        print("\n  5. Detection AUROC on the testable traces (re-executes each trace program)")
        data = []
        for r in rows:
            pr = [probes[r["id"]][k] for k in sorted(probes.get(r["id"], {}))]
            if not pr or r.get("p_wrong") is None:
                continue
            ms = mpv.detection_score(r["question"], r["trace"], extract_final_answer(r["trace"]), pr)
            if ms is None:
                continue
            data.append((ms, float(r["p_wrong"]), 0 if pq[r["id"]]["pass1"] else 1))
        ys = [y for *_, y in data]
        print(f"     n = {len(data)} ({sum(ys)} wrong)")
        print(f"     probe alone    {auroc([m for m, _, _ in data], ys):.3f}")
        print(f"     p_wrong alone  {auroc([p for _, p, _ in data], ys):.3f}")
        for w in (0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9):
            tag = "   <- equal weights (reported)" if w == 0.5 else ""
            print(f"     blend w={w:<4}   {auroc([w*m + (1-w)*p for m, p, _ in data], ys):.3f}{tag}")

    R_tr, D_tr = a.train_R, a.train_D
    det_rep = Path(a.paper_dir) / "detector" / "ctc2_report.json"
    bp = {}
    if det_rep.exists():
        bp = (json.load(open(det_rep)).get("detect", {}) or {}).get("budget_precision") or {}
    if bp:
        n_cal = (json.load(open(det_rep))["detect"].get("calibration_n") or 1500)
        rows6 = [(float(b), int(round(float(b) * n_cal)), float(v))
                 for b, v in sorted(bp.items(), key=lambda x: float(x[0]))]
        src = "[RECOMPUTED from the shipped detector's out-of-fold calibration]"
    else:
        rows6 = [(0.1, 150, 0.973), (0.2, 300, 0.957), (0.4, 600, 0.907),
                 (0.5, 750, 0.880), (0.7, 1050, 0.821), (1.0, 1500, 0.712)]
        src = ("[RECORDED constants from run_ctc_validate.py audit D67 -- the shipped "
               "ctc2_report.json has no calibration table]")
    print(f"\n  6. Training-split calibration (Appendix): net = TP*R - FP*D, "
          f"R={R_tr:.1%}, D={D_tr:.1%}, break-even {D_tr/(R_tr+D_tr):.1%}")
    print(f"     {src}")
    for bud, k, prec in rows6:
        t = round(prec * k)
        print(f"     {bud:4.0%}  flagged {k:5d}  TP {t:5d}  FP {k-t:4d}  net {t*R_tr - (k-t)*D_tr:+7.1f}")

    print("\n  7. Diagnostics that used to be typed in by hand")
    if has_types and all("flagged" in d for d in pq.values()):
        fb = defaultdict(lambda: [0, 0])
        th = [0, 0]; thf = [0, 0]
        for d in pq.values():
            t = d["true_type"]
            fb[t][1] += 1; fb[t][0] += bool(d["flagged"])
            if t != "CORRECT" and d.get("predicted_type"):
                th[1] += 1; th[0] += d["predicted_type"] == t
                if d["flagged"]:
                    thf[1] += 1; thf[0] += d["predicted_type"] == t
        print("     detector flag rate by true type   [RECOMPUTED]")
        for t, (k, m) in sorted(fb.items(), key=lambda x: -x[1][1]):
            print(f"       {t:13s} {k:4d}/{m:<4d} {k/m:6.1%}")
        print(f"     type head on test: {th[0]}/{th[1]} = {th[0]/max(th[1],1):.3f} of wrong traces,"
              f" {thf[0]}/{thf[1]} = {thf[0]/max(thf[1],1):.3f} of flagged wrong   [RECOMPUTED]")
    elif "detector_flag_rate_by_type" in rep:
        print("     [READ from mpv_report.json]")
        for t, d in rep["detector_flag_rate_by_type"].items():
            print(f"       {t:13s} {d['flagged']:4d}/{d['n']:<4d} {d['flagged']/d['n']:6.1%}")
        th = rep.get("type_head_accuracy", {})
        print(f"     type head on test: {th.get('all_wrong', float('nan')):.3f} of wrong traces")
    else:
        print("     not in these stored outputs -- re-run score_mpv.py (fixed) to produce them")
    qa = rep.get("qprime_accuracy")
    if qa:
        print(f"     model accuracy on Q': {qa['right']}/{qa['n']} = {qa['acc']:.1%}"
              f"  (pass-1 on the same questions {qa['pass1_acc_same_questions']:.1%})"
              "   [READ from mpv_report.json; computed by score_mpv.py]")
    else:
        print("     model accuracy on Q': needs gold -- re-run score_mpv.py (fixed)")
    print("=" * 72)


if __name__ == "__main__":
    main()
