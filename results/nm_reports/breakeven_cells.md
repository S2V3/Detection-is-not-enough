| cell | n | error rate | AUROC | predicted gain (PI95) | observed gain | regime pred/obs | P1 | P2 | P3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-2B|GSM8K-Platinum | 400 | 25.8% | 0.782 | +12.0 ([-6, 31]) | 7 | repair-limited / repair-limited | pass | pass | pass |
| Llama-2-7B|GSM8K | 400 | 71.8% | 0.764 | +19.0 ([4, 35]) | 3 | repair-limited / repair-limited | FAIL | - | pass |
| Qwen3.5-4B|GSM8K-Platinum | 400 | 7.5% | 0.787 | +8.0 ([-3, 20]) | 11 | repair-limited / repair-limited | pass | pass | pass |

P4: rank by observed gain [1, 0, 2] | by AUROC [1, 0, 2] | by the rule's prediction [1, 2, 0]
