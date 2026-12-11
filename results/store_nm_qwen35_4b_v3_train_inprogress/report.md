# FADE — GSM8K run report

**Model** `Qwen/Qwen3.5-4B` · **frozen** (no weight updates)  
**Strategy** 2 = `few_shot` · **Retrieval** `3stage` · **Eval split** `train`  
**Generation** `v5-hashline` · **Embeddings** `minilm`

## 1. Headline results

| Metric | Value |
|---|---|
| Problems evaluated | 250 |
| **Pass-1 accuracy** (first attempt) | **92.4%** (231/250) |
| **Final accuracy** (after retry) | **94.4%** (236/250) |
| Recovered by retry | +5 (2.0% of all problems) |
| GOOD traces in pool | 163 |

## 2. Retry-worthiness — does the classifier predict which failures are worth retrying?

MEDIUM-labelled failures should recover far more often than BAD ones. If the gap is ~0, the label is not a property.

| Iter | MEDIUM recovered | BAD recovered | Gap (MEDIUM−BAD) |
|---|---|---|---|
| 1 | 1/4 (25%) | 4/15 (27%) | **-0.017** |

## 3. Recovery by diagnosed failure type

| Diagnosis | Recovered on retry |
|---|---|
| SM | 2 |
| TR | 2 |
| AL | 1 |

## 4. Pass-1 distribution

| Diagnosis (non-GOOD traces) | Count |
|---|---|
| AL | 12 (63%) |
| TR | 3 (16%) |
| SM | 2 (11%) |
| UNCLASSIFIED | 1 (5%) |
| WP | 1 (5%) |

## 5. Accuracy by problem category

| Category | Correct / Total | Accuracy |
|---|---|---|
| logic | 5/5 | 100.0% |
| monetary | 55/57 | 96.5% |
| rate | 15/16 | 93.8% |
| time | 57/62 | 91.9% |
| counting | 99/110 | 90.0% |

## 6. Extraction health

Confirms the accuracy number reflects the model, not parsing bugs.

| Check | Value |
|---|---|
| Traces emitting `####` | 250/250 |
| Did the work (E≥0.8) but scored wrong | 6 |
| Gold value in trace but scored wrong | 5 |

## 7. Cost

| Metric | Value |
|---|---|
| Generations | 269 |
| Seconds / generation | 21.65 |
| Wall time | 5824 s (1.6 h) |
| Projected full-GSM8K-train | 44.94 GPU-h |

---
*Reproduce: config in `config_snapshot.json`; per-attempt detail in `results.jsonl`; per-problem outcomes in `results.csv`.*
