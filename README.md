# Detection Is Not Enough

Code and results for the paper

> **Detection Is Not Enough: Targeted Retries Break Correct Answers**
> Vaidehi Hegde, Indian Institute of Technology (Indian School of Mines) Dhanbad
> arXiv: [2610.30200](https://arxiv.org/abs/2610.30200) (version 2). The PDF and LaTeX source are in [`paper_v2/`](paper_v2/).

Version 2 asks what happens after a detector flags an answer. A detect-then-retry pipeline is run on Qwen3.5-2B and Qwen3.5-4B (GSM8K-Platinum and GSM-Symbolic P1), and on every flagged question a *targeted* retry, which names a predicted error type, is compared with a *generic* retry. The main results:

1. Both retries fix about as many wrong answers (63 and 57 of 132), but the targeted retry breaks more of the flagged correct answers (68 against 37 of 202; discordant 41 against 10, exact McNemar p = 1.5e-5).
2. In a control experiment on Qwen3.5-4B / GSM8K-Platinum, where every question is retried, a targeted prompt broke 4.9% (predicted type) and 6.2% (random type) of correct answers, against 1.4% for a retry that is only told the answer was wrong and 1.9% for a generic retry.
3. A break-even rule, precision > D / (R + D), explains why the same detector gains with one retry and loses with the other.

Version 1 (LLaMA-2-7B-chat on GSM8K, the static detector and the metamorphic probe) is described further down. Its code and stored outputs are unchanged.

## Check the version 2 numbers (CPU only)

The stored outputs of every version 2 run are in `results/nm_qwen35_*` (one folder per model, split and shard). The tables in the paper come from two reports that are already in the repository:

- [`results/nm_reports_v2/v2_report.md`](results/nm_reports_v2/v2_report.md): targeted against generic retries, the control experiment, the break-even rule per retry, the per-question rule, and the probe-gated policies. Produced by `src/nm_v2.py`.
- [`results/nm_reports/breakeven_cells.md`](results/nm_reports/breakeven_cells.md) and `results/nm_reports/qwen35_*_v3/`: detector AUROC, first-attempt accuracy and the held-out break-even predictions. Produced by `src/nm_tables.py` and `src/nm_breakeven.py`.

A few numbers in the text (the control experiment split by targeted prompt and generic fallback, the control experiment by error type, and the share of traces with retracted equations) come from one extra script:

```bash
pip install -r requirements.txt
python src/v2_checks/control_details.py
```

It downloads the original GSM8K test answers once from `github.com/openai/grade-school-math`. [`REPRODUCE.md`](REPRODUCE.md) maps each number in the paper to its source. The figures are drawn by `paper_v2/figures/make_figures.py` from numbers copied out of these reports.

## Running the version 2 pipeline

The runs used Kaggle (two NVIDIA T4s). The Qwen models were prompted as plain text without their chat template, with thinking disabled, repetition penalty 1.15 and at most 1,024 new tokens. The notebooks run in this order:

| Stage | Notebook |
|---|---|
| pilot (200 questions) | `fade_pilot_kaggle.ipynb` |
| train run: exemplar pool and detector | `fade_qwen_train_kaggle.ipynb`, `fade_qwen2b_train_kaggle.ipynb` |
| test run on GSM8K-Platinum | `fade_qwen_test_kaggle.ipynb`, `fade_qwen2b_test_kaggle.ipynb` |
| held-out calibration and GSM-Symbolic P1 | `fade_qwen_extras_kaggle.ipynb`, `fade_qwen2b_heldout_kaggle.ipynb` |
| baseline re-runs after a resampling fix | `fade_qwen_resample_fix_kaggle.ipynb`, `fade_qwen2b_resample_fix_kaggle.ipynb` |
| control experiment (every question retried four ways) | `fade_v2_placebo_kaggle.ipynb` (`src/run_placebo.py`) |
| scoring and tables (CPU) | `fade_score_kaggle.ipynb`, `fade_v2_analysis_kaggle.ipynb` |
| repairing interrupted stores, if needed | `fade_heal_stores_kaggle.ipynb` |
| code tests without a GPU | `fade_tests_kaggle.ipynb` (the same tests are in `tests/`) |

In the code the control experiment is called the *placebo* and the targeted retry the *typed* retry or *cure*.

# Version 1

> **Detection Is Not Enough: Reasoning Traces as Testable Program Hypotheses**

The first version asks how far a single chain-of-thought trace can be verified with no reference solution, no judge model and no weight update, using a frozen LLaMA-2-7B-chat on GSM8K. It reports three findings:

1. A static detector that checks a trace against itself reaches AUROC 0.741 on the test set, and most failures (67.1%) contain no false equation.
2. A **metamorphic probe** that extracts a program from the trace, executes it on a perturbed question and compares the prediction with the same model's answer exposes many of those failures.
3. No tested retry policy improves accuracy significantly, and an accounting identity shows why: a flag pays only when detector precision exceeds `D / (R + D)`.

Every measurement in the pipeline is made with regular expressions and `sympy`; no language model grades anything.

## Check the version 1 numbers (CPU only, about two minutes)

```bash
pip install -r requirements.txt
cd src
python check_paper_numbers.py
```

This recomputes, from the stored test outputs in [`results/paper_v1/`](results/paper_v1/), the probe verdict table, the refutation rate by failure type, the accuracy of every policy with McNemar tests, the repair and damage rates and break-even precision, the detection AUROCs (including the blend over a grid of weights) and the training-split calibration table. [`REPRODUCE.md`](REPRODUCE.md) maps each number in the paper to the script and file it comes from.

# The repository

## Repository layout

```
Detection-is-not-enough/
├── README.md               this file
├── REPRODUCE.md            paper number -> script -> stored output
├── requirements.txt
├── CITATION.cff
├── paper_v2/               version 2 PDF, LaTeX source and figures
├── src/                    all pipeline code (flat; run every command from src/)
│   ├── artifacts/          fixed seed selection and evaluation order
│   ├── v2_checks/          extra checks for version 2
│   └── check_paper_numbers.py
├── tests/                  code tests with the model stubbed out (CPU)
├── notebooks/              the Kaggle notebooks that ran each stage
└── results/
    ├── paper_v1/           the stored outputs behind version 1's test results
    ├── nm_qwen35_*/        the stored outputs of every version 2 run
    ├── nm_reports/         version 2 tables and break-even checks
    ├── nm_reports_v2/      version 2 analyses (nm_v2.py)
    ├── legacy_exports/     flat exports of earlier runs, kept for history
    └── README.md           index of the full run archive (see below)
```

The modules in `src/` import each other by name, so they are kept in one directory and every script is run from inside `src/`.

## What the main modules do

The code uses project-internal names; the paper uses descriptive ones.

| In the code | In the paper | Main files |
|---|---|---|
| `kaggle_run.py` | the generation pipeline: first attempt, diagnosis, retry | `kaggle_run.py`, `generation.py`, `exemplar_selector.py`, `similarity.py`, `loopguard.py`, `preprocessing.py` |
| extraction and scoring | equation chain and the four trace signals | `extraction.py`, `components.py`, `categorizer.py`, `classification.py` |
| diagnosis | failure taxonomy (WP, SM, CE, ST, AL, NR, TR, UNCLASSIFIED) | `diagnosis.py`, `negatives.py`, `cure_bank.py`, `symbolic_repair.py` |
| CTC (v2) | static detector `p_wrong` and its type head | `ctc.py`, `ctc_data.py`, `ctc_features.py`, `ctc_train2.py`, `run_ctc_validate.py` |
| MPV | metamorphic probe | `mpv.py`, `run_mpv.py`, `score_mpv.py`, `blend_check.py`, `mpv_offline_check.py` |
| selector | gold-free choice between first attempt and retry | `selector.py`, `score_selector.py` |
| statistics | McNemar and Fisher tests, intervals | `stats.py` |

Other groups of scripts belong to work that is not part of the paper's first version: `fst_*`, `features.py`, `run_predictive.py` and `run_stability.py` (predicting the failure type before the first attempt); `run_multicure.py` and `score_multicure.py`. The `nm_*` scripts, `run_baselines.py` and `run_placebo.py` belong to version 2.

## Running the version 1 pipeline

The experiments ran on Kaggle (one NVIDIA T4) with `meta-llama/Llama-2-7b-chat-hf`, frozen, `max_new_tokens = 320`, an exemplar budget of 8 and three-stage retrieval from a pool of the model's own correct traces. Each notebook in `notebooks/` clones this repository and runs one stage:

| Stage | Notebook | Entry point |
|---|---|---|
| training run (first attempts, diagnosis, retries) | `fade-typed.ipynb`, `fade-generic.ipynb` | `kaggle_run.py` |
| static detector training | `ctc-train.ipynb` | `ctc_data.py`, `ctc_train2.py` |
| held-out development check | `ctc-validate.ipynb` | `run_ctc_validate.py` |
| test run | `fade_ctc_test.ipynb` | `run_ctc_validate.py` |
| metamorphic probe and scoring | — | `run_mpv.py`, `score_mpv.py`, `blend_check.py` |
| selection policies | `fade_selector.ipynb` | `selector.py`, `score_selector.py` |

The notebooks expect two Kaggle secrets: `HF_TOKEN` (to download the model) and `GH_TOKEN` (to push run outputs to the run archive described below). No token is stored in this repository.

## Run archive

Every run pushed its raw outputs, checkpoint by checkpoint, to the [`results` branch of S2V3/fade](https://github.com/S2V3/fade/tree/results) (62 runs, about 550 MB). This repository holds the code and the outputs behind the paper; [`results/README.md`](results/README.md) indexes the archive. The trained detector (`ctc2.joblib`, 85 MB) is in the archive at `results/ctc2_audit2_latest/`.

## Citation

See [`CITATION.cff`](CITATION.cff).
