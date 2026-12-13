# Paper v2 analyses

## 5. Probe-gated repair

| cell | policy | retried | fixed | broke | net | 95% CI |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-4B GSM8K-Platinum | typed | flagged | replace (no gate) | 50 | 12 | 4 | +8 | [1, 16] |
| Qwen3.5-4B GSM8K-Platinum | typed | flagged | replace if the probe supports the retry | 2 | 2 | 0 | +2 | [0, 5] |
| Qwen3.5-4B GSM8K-Platinum | typed | flagged | replace unless the probe supports pass-1 | 32 | 11 | 4 | +7 | [0, 15] |
| Qwen3.5-4B GSM8K-Platinum | generic | flagged | replace (no gate) | 50 | 12 | 3 | +9 | [2, 17] |
| Qwen3.5-4B GSM8K-Platinum | generic | flagged | replace if the probe supports the retry | 2 | 2 | 0 | +2 | [0, 5] |
| Qwen3.5-4B GSM8K-Platinum | generic | flagged | replace unless the probe supports pass-1 | 32 | 12 | 2 | +10 | [3, 17] |
| Qwen3.5-4B GSM8K-Platinum | generic | every question | pass-1 refuted and retry supported | 2 | 2 | 0 | +2 | [0, 5] |
| Qwen3.5-4B GSM-Sym P1 | typed | flagged | replace (no gate) | 127 | 20 | 26 | -6 | [-19, 7] |
| Qwen3.5-4B GSM-Sym P1 | typed | flagged | replace if the probe supports the retry | 9 | 4 | 2 | +2 | [-3, 7] |
| Qwen3.5-4B GSM-Sym P1 | typed | flagged | replace unless the probe supports pass-1 | 102 | 19 | 21 | -2 | [-14, 10] |
| Qwen3.5-4B GSM-Sym P1 | generic | flagged | replace (no gate) | 127 | 16 | 12 | +4 | [-6, 14] |
| Qwen3.5-4B GSM-Sym P1 | generic | flagged | replace if the probe supports the retry | 4 | 3 | 0 | +3 | [0, 7] |
| Qwen3.5-4B GSM-Sym P1 | generic | flagged | replace unless the probe supports pass-1 | 102 | 15 | 10 | +5 | [-5, 15] |
| Qwen3.5-4B GSM-Sym P1 | generic | every question | pass-1 refuted and retry supported | 6 | 4 | 1 | +3 | [-1, 7] |
| Qwen3.5-2B GSM8K-Platinum | typed | flagged | replace (no gate) | 157 | 31 | 38 | -7 | [-23, 9] |
| Qwen3.5-2B GSM8K-Platinum | typed | flagged | replace if the probe supports the retry | 13 | 10 | 1 | +9 | [3, 16] |
| Qwen3.5-2B GSM8K-Platinum | typed | flagged | replace unless the probe supports pass-1 | 133 | 30 | 31 | -1 | [-16, 14] |
| Qwen3.5-2B GSM8K-Platinum | generic | flagged | replace (no gate) | 157 | 29 | 22 | +7 | [-7, 21] |
| Qwen3.5-2B GSM8K-Platinum | generic | flagged | replace if the probe supports the retry | 12 | 7 | 2 | +5 | [0, 11] |
| Qwen3.5-2B GSM8K-Platinum | generic | flagged | replace unless the probe supports pass-1 | 133 | 28 | 18 | +10 | [-3, 24] |
| Qwen3.5-2B GSM8K-Platinum | generic | every question | pass-1 refuted and retry supported | 16 | 12 | 1 | +11 | [4, 18] |

## 2. Typed vs generic retry on the same flagged questions

| cell | right answers | broken by typed | by generic | typed-only / generic-only | McNemar p | wrong answers | fixed by typed | by generic | p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-4B GSM8K-Platinum | 34 | 4 | 3 | 3 / 2 | 1 | 16 | 12 | 12 | 1 |
| Qwen3.5-4B GSM-Sym P1 | 85 | 26 | 12 | 16 / 2 | 0.00131 | 42 | 20 | 16 | 0.424 |
| Qwen3.5-2B GSM8K-Platinum | 83 | 38 | 22 | 22 / 6 | 0.00372 | 74 | 31 | 29 | 0.845 |

Pooled over cells: correct answers broken only by typed 41, only by generic 10 (exact McNemar p = 1.47e-05). Wrong answers fixed only by typed 24, only by generic 18 (p = 0.441).

- Qwen3.5-4B GSM8K-Platinum: typed breaks by cure type {'AL': 3, 'WP': 1}; with prefill 4; how {'typed retry gave a different wrong answer': 4}; pass-1 was probe-supported in 0 of them
- Qwen3.5-4B GSM-Sym P1: typed breaks by cure type {'AL': 25, 'TR': 1}; with prefill 25; how {'typed retry gave a different wrong answer': 24, 'symbolic repair changed the number': 2}; pass-1 was probe-supported in 5 of them
- Qwen3.5-2B GSM8K-Platinum: typed breaks by cure type {'WP': 5, 'AL': 26, 'GENERIC(gated)': 5, 'NR': 1, 'TR': 1}; with prefill 32; how {'typed retry gave a different wrong answer': 36, 'symbolic repair changed the number': 2}; pass-1 was probe-supported in 7 of them

## 3. Break-even rule per retry arm (sign prediction)

R and D come from one half of the flagged questions, the sign of the gain is predicted on the other half (200 random splits). Held-out: generic arm predicted from the held-out store.

| cell | arm | test R / D | break-even precision | detector precision | net (95% CI) | split-half sign accuracy | held-out prediction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-4B GSM8K-Platinum | typed (shipped) | 75.0% / 11.8% (n 16/34) | 13.6% | 32.0% | +8 [1, 16] | 95.7% (n 394) | - |
| Qwen3.5-4B GSM8K-Platinum | generic | 75.0% / 8.8% (n 16/34) | 10.5% | 32.0% | +9 [2, 17] | 99.7% (n 392) | gain (right) |
| Qwen3.5-4B GSM-Sym P1 | typed (shipped) | 47.6% / 30.6% (n 42/85) | 39.1% | 33.1% | -6 [-19, 7] | 62.4% (n 367) | - |
| Qwen3.5-4B GSM-Sym P1 | generic | 38.1% / 14.1% (n 42/85) | 27.0% | 33.1% | +4 [-6, 14] | 61.1% (n 352) | - |
| Qwen3.5-2B GSM8K-Platinum | typed (shipped) | 41.9% / 45.8% (n 74/83) | 52.2% | 47.1% | -7 [-23, 9] | 66.9% (n 362) | - |
| Qwen3.5-2B GSM8K-Platinum | generic | 39.2% / 26.5% (n 74/83) | 40.3% | 47.1% | +7 [-7, 21] | 68.3% (n 375) | gain (right) |

## 4. Feedback placebo (every question retried under each arm)

**Qwen3.5-4B GSM8K-Platinum** (400 questions)

| retry | broke correct answers | fixed wrong answers |
| --- | --- | --- |
| generic (no instruction) | 7/370 (1.9%) | 18/30 (60.0%) |
| told wrong | 5/370 (1.4%) | 17/30 (56.7%) |
| typed, random type | 23/370 (6.2%) | 24/30 (80.0%) |
| typed, true type | 18/370 (4.9%) | 18/30 (60.0%) |

- generic (no instruction) -> told wrong: 1 extra breaks vs 3 fewer (exact p = 0.625)
- told wrong -> typed, random type: 22 extra breaks vs 4 fewer (exact p = 0.000534)
- typed, random type -> typed, true type: 11 extra breaks vs 16 fewer (exact p = 0.442)


## 1. Per-question retry rule vs one global threshold (generic retry)

| cell | n | per-question rule: retried / net | global threshold: retried / net | difference (95% CI) | ceiling |
| --- | --- | --- | --- | --- | --- |
| Qwen3.5-4B GSM8K-Platinum | 400 | 386 / +10 | 267 / +12 | -2 [-6, 2] | 18 |
| Qwen3.5-4B GSM-Sym P1 | 400 | 294 / +5 | 396 / +10 | -5 [-13, 3] | 30 |
| Qwen3.5-2B GSM8K-Platinum | 400 | 200 / +3 | 129 / +2 | +1 [-8, 10] | 40 |

retry arm cg; 5-fold cross-fitting over all cells' test and held-out rows; a row is only ever scored by models fitted without it
