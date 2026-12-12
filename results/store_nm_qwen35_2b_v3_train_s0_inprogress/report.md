# FADE — GSM8K run report

**Model** `Qwen/Qwen3.5-2B` · **frozen** (no weight updates)  
**Strategy** 2 = `few_shot` · **Retrieval** `3stage` · **Eval split** `train`  
**Generation** `v5-hashline` · **Embeddings** `minilm`

## 1. Headline results

| Metric | Value |
|---|---|
| Problems evaluated | 250 |
| **Pass-1 accuracy** (first attempt) | **76.0%** (190/250) |
| **Final accuracy** (after retry) | **85.6%** (214/250) |
| Recovered by retry | +24 (9.6% of all problems) |
| GOOD traces in pool | 131 |

## 2. Retry-worthiness — does the classifier predict which failures are worth retrying?

MEDIUM-labelled failures should recover far more often than BAD ones. If the gap is ~0, the label is not a property.

| Iter | MEDIUM recovered | BAD recovered | Gap (MEDIUM−BAD) |
|---|---|---|---|
| 1 | 7/14 (50%) | 17/46 (37%) | **+0.130** |

## 3. Recovery by diagnosed failure type

| Diagnosis | Recovered on retry |
|---|---|
| AL | 13 |
| WP | 8 |
| TR | 2 |
| SM | 1 |

## 4. Pass-1 distribution

| Diagnosis (non-GOOD traces) | Count |
|---|---|
| AL | 39 (65%) |
| WP | 13 (22%) |
| TR | 4 (7%) |
| SM | 2 (3%) |
| UNCLASSIFIED | 1 (2%) |
| ST | 1 (2%) |

## 5. Accuracy by problem category

| Category | Correct / Total | Accuracy |
|---|---|---|
| logic | 5/5 | 100.0% |
| monetary | 45/57 | 79.0% |
| time | 47/62 | 75.8% |
| counting | 82/110 | 74.6% |
| rate | 11/16 | 68.8% |

## 6. Extraction health

Confirms the accuracy number reflects the model, not parsing bugs.

| Check | Value |
|---|---|
| Traces emitting `####` | 250/250 |
| Did the work (E≥0.8) but scored wrong | 16 |
| Gold value in trace but scored wrong | 19 |

## 7. Cost

| Metric | Value |
|---|---|
| Generations | 181 |
| Seconds / generation | 22.1 |
| Wall time | 4001 s (1.1 h) |
| Projected full-GSM8K-train | 45.89 GPU-h |

---
*Reproduce: config in `config_snapshot.json`; per-attempt detail in `results.jsonl`; per-problem outcomes in `results.csv`.*
