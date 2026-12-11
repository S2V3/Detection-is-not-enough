# FADE — GSM8K run report

**Model** `Qwen/Qwen3.5-4B` · **frozen** (no weight updates)  
**Strategy** 2 = `few_shot` · **Retrieval** `3stage` · **Eval split** `train`  
**Generation** `v5-hashline` · **Embeddings** `minilm`

## 1. Headline results

| Metric | Value |
|---|---|
| Problems evaluated | 250 |
| **Pass-1 accuracy** (first attempt) | **92.0%** (230/250) |
| **Final accuracy** (after retry) | **94.8%** (237/250) |
| Recovered by retry | +7 (2.8% of all problems) |
| GOOD traces in pool | 171 |

## 2. Retry-worthiness — does the classifier predict which failures are worth retrying?

MEDIUM-labelled failures should recover far more often than BAD ones. If the gap is ~0, the label is not a property.

| Iter | MEDIUM recovered | BAD recovered | Gap (MEDIUM−BAD) |
|---|---|---|---|
| 1 | 2/3 (67%) | 5/17 (29%) | **+0.372** |

## 3. Recovery by diagnosed failure type

| Diagnosis | Recovered on retry |
|---|---|
| AL | 5 |
| WP | 2 |

## 4. Pass-1 distribution

| Diagnosis (non-GOOD traces) | Count |
|---|---|
| AL | 15 (75%) |
| WP | 3 (15%) |
| SM | 1 (5%) |
| CE | 1 (5%) |

## 5. Accuracy by problem category

| Category | Correct / Total | Accuracy |
|---|---|---|
| logic | 5/5 | 100.0% |
| counting | 101/106 | 95.3% |
| monetary | 55/60 | 91.7% |
| rate | 11/12 | 91.7% |
| time | 58/67 | 86.6% |

## 6. Extraction health

Confirms the accuracy number reflects the model, not parsing bugs.

| Check | Value |
|---|---|
| Traces emitting `####` | 250/250 |
| Did the work (E≥0.8) but scored wrong | 7 |
| Gold value in trace but scored wrong | 8 |

## 7. Cost

| Metric | Value |
|---|---|
| Generations | 270 |
| Seconds / generation | 23.93 |
| Wall time | 6461 s (1.8 h) |
| Projected full-GSM8K-train | 49.67 GPU-h |

---
*Reproduce: config in `config_snapshot.json`; per-attempt detail in `results.jsonl`; per-problem outcomes in `results.csv`.*
