# FADE — GSM8K run report

**Model** `Qwen/Qwen3.5-2B` · **frozen** (no weight updates)  
**Strategy** 2 = `few_shot` · **Retrieval** `3stage` · **Eval split** `train`  
**Generation** `v5-hashline` · **Embeddings** `minilm`

## 1. Headline results

| Metric | Value |
|---|---|
| Problems evaluated | 250 |
| **Pass-1 accuracy** (first attempt) | **77.2%** (193/250) |
| **Final accuracy** (after retry) | **85.6%** (214/250) |
| Recovered by retry | +21 (8.4% of all problems) |
| GOOD traces in pool | 131 |

## 2. Retry-worthiness — does the classifier predict which failures are worth retrying?

MEDIUM-labelled failures should recover far more often than BAD ones. If the gap is ~0, the label is not a property.

| Iter | MEDIUM recovered | BAD recovered | Gap (MEDIUM−BAD) |
|---|---|---|---|
| 1 | 6/13 (46%) | 15/44 (34%) | **+0.121** |

## 3. Recovery by diagnosed failure type

| Diagnosis | Recovered on retry |
|---|---|
| AL | 11 |
| WP | 5 |
| NR | 2 |
| CE | 1 |
| SM | 1 |
| TR | 1 |

## 4. Pass-1 distribution

| Diagnosis (non-GOOD traces) | Count |
|---|---|
| AL | 35 (61%) |
| WP | 11 (19%) |
| TR | 5 (9%) |
| SM | 2 (4%) |
| NR | 2 (4%) |
| CE | 1 (2%) |
| UNCLASSIFIED | 1 (2%) |

## 5. Accuracy by problem category

| Category | Correct / Total | Accuracy |
|---|---|---|
| logic | 5/5 | 100.0% |
| counting | 91/106 | 85.9% |
| rate | 10/12 | 83.3% |
| monetary | 43/60 | 71.7% |
| time | 44/67 | 65.7% |

## 6. Extraction health

Confirms the accuracy number reflects the model, not parsing bugs.

| Check | Value |
|---|---|
| Traces emitting `####` | 250/250 |
| Did the work (E≥0.8) but scored wrong | 14 |
| Gold value in trace but scored wrong | 14 |

## 7. Cost

| Metric | Value |
|---|---|
| Generations | 176 |
| Seconds / generation | 20.02 |
| Wall time | 3524 s (1.0 h) |
| Projected full-GSM8K-train | 41.56 GPU-h |

---
*Reproduce: config in `config_snapshot.json`; per-attempt detail in `results.jsonl`; per-problem outcomes in `results.csv`.*
