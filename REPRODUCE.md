# Reproducing the paper's numbers

## Version 2

Stored outputs are in `results/nm_qwen35_{2b,4b}_v3_*`. Correctness is scored against GSM8K-Platinum or GSM-Symbolic P1 only after generation, in `score_mpv.py` and `nm_v2.py`. Section numbers refer to version 2 of the paper.

| Paper result | Value | Source |
|---|---|---|
| Detector, per setting (Table 1) | AUROC 0.787 / 0.739 / 0.782 / 0.764; first-attempt accuracy; flags | `results/nm_reports/qwen35_*_v3/main_table.md`, `results/nm_reports/breakeven_cells.md` |
| Recall, false-alarm rate, precision (Table 1) | e.g. Qwen3.5-4B Platinum 16/30, 34/370, 16/50 | flagged and correct counts in `v2_report.md` section 2 |
| Targeted vs generic retry on flagged questions (Table 3, Fig. 1) | broke 68 vs 37 of 202; discordant 41/10, p = 1.47e-5; fixed 63 vs 57 of 132, p = 0.441 | `results/nm_reports_v2/v2_report.md`, section 2 |
| Control experiment (Section 5, Fig. 2) | broke 7 / 5 / 23 / 18 of 370; told-wrong vs random type p = 0.000534 | `v2_report.md`, section 4 |
| Control experiment, targeted prompts vs generic fallbacks; by error type (Section 5, Appendix C) | 18/313 vs 1/59; random AL 0/71, CE 8/110, SM 7/94, WP 9/97 | `python src/v2_checks/control_details.py split bytype` (scored against the original GSM8K answers) |
| Break-even per retry (Section 6, Fig. 3) | e.g. Qwen3.5-2B targeted 52.2%, generic 40.3% at precision 47.1% | `v2_report.md`, section 3 |
| Held-out prediction checks (Section 6) | +12 [-6, 31] vs 7; +8 [-3, 20] vs 11; LLaMA-2 +19 [4, 35] vs 3 | `results/nm_reports/breakeven_cells.md` |
| Per-question rule vs global threshold (Section 6, Appendix A) | -2 [-6, 2], -5 [-13, 3], +1 [-8, 10] | `v2_report.md`, section 1 |
| Probe-gated retries (Section 7, Fig. 4, Appendix B) | Qwen3.5-2B -7 [-23, 9] to +9 [3, 16] | `v2_report.md`, section 5 |
| Retracted equations in first-attempt traces (Section 8) | 3.2%, 6.8%, 10.8% | `python src/v2_checks/control_details.py selfcorr` |
| Type predictor vs rules (Appendix D) | 74/103, 57/66, 22/28 | `TYPE HEAD` lines printed by `score_mpv.py` |

## Version 1

All test-set numbers below are recomputed by `src/check_paper_numbers.py` from the stored outputs in `results/paper_v1/test/`, which is a copy of the run `store_ctctest_audit2_a1_final_20260903_144740` in the [`results` branch of S2V3/fade](https://github.com/S2V3/fade/tree/results). Correctness labels come from `mpv_per_question.jsonl`, written by `score_mpv.py` after the reference answers were opened once, at the end of the run.

| Paper result | Value | Recomputed from |
|---|---|---|
| Static detector AUROC, test | 0.741 | `results.jsonl` (`p_wrong`) + `mpv_per_question.jsonl` |
| Static detector AUROC, development (400) | 0.770 | `paper_v1/dev/run_summary.json` (`auroc`) |
| Flags at the 40% cut (`p_wrong >= 0.683`) | 540 (40.9%), precision 87.6% | `results.jsonl` (`flagged`) |
| Repair rate R, damage rate D | 58/473 = 12.3%, 50/67 = 74.6% | `mpv_per_question.jsonl` (`pass1`, `retry`) |
| Break-even precision, net change | 85.9%, +8 | as above |
| Probe coverage | 988 probes over 937 of 1,319 questions; 847 with a parseable first answer | `mpv_probes.jsonl`, `mpv_report.json` (`detection.n`) |
| Questions decided by probe evidence | 90 | `mpv_report.json` (`reasons`: metamorphic 68 + program 22) |
| Probe verdicts | supported 241 (146 correct, 60.6%); refuted 606 (122 correct); base rate 31.6%; odds ratio 6.1; Fisher p = 5.6e-29 | `mpv_report.json` (`support_precision`) |
| Refutation by failure type | e.g. WP 140/180, SM 157/185, correct traces 122/268 | `mpv_report.json` (`refuted_by_type`) |
| Accuracy of every policy | pass-1 367 (27.82%) ... select (metamorphic) 382 (28.96%), McNemar p = 0.091 | `mpv_report.json` |
| Detection AUROC on the 847 testable traces | p_wrong 0.740, probe 0.698, equal-weight blend 0.773 (0.769–0.778 over weights 0.1–0.9) | `results.jsonl` + `mpv_probes.jsonl`, re-executed with `mpv.py` |
| Training-split calibration table | 10% +20.4 ... 40% +44.7 ... 100% −158.5 | rows recorded in `run_ctc_validate.py` (audit D67), recomputed as TP·R − FP·D with R = 16.1%, D = 76.5% |

Numbers that come from the training run (failure taxonomy, repair rates on the 1,068 training failures, out-of-fold detector estimates) are produced by `kaggle_run.py`, `diagnosis.py` and `ctc_train2.py` from the training stores in the run archive; see `results/README.md`.
