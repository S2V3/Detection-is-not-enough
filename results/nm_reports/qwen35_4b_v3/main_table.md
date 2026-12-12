| Metric | Llama-2-7B|GSM8K | Llama-2-7B|GSM-Sym P1 | Qwen3.5-4B|GSM8K-Platinum | Qwen3.5-4B|GSM-Sym P1 |
|---|---|---|---|---|
| n questions | 400 | 196 | 400 | 400 |
| Pass-1 accuracy | 28.2% | 6.6% | 92.5% | 83.5% |
| Wrong traces with no false equation | 72.5% | 43.7% | 66.7% | 65.2% |
| Static detector AUROC | 0.764 | 0.756 | 0.787 | 0.739 |
| Flagged / precision (pi) | 153 / 88.2% | 148 / 95.9% | 50 / 32.0% | 127 / 33.1% |
| Probe coverage | 71.0% | 0.0% | 84.8% | 79.5% |
| Model accuracy on Q' (alpha) | 24.5% | -- | 69.4% | 28.7% |
| Probe support precision vs base | 69.2% vs 32.8% | -- vs -- | 97.9% vs 95.8% | 94.1% vs 88.1% |
| Probe odds ratio / lift | 11.1 / 2.11x | -- / --x | 5.1 / 1.02x | 3.2 / 1.07x |
| Probe refutes correct traces | 35.7% | -- | 26.2% | 52.4% |
| 2nd sample: agree precision vs base | 65.6% vs 32.8% | -- vs -- | 96.8% vs 93.9% | 96.1% vs 88.1% |
| Shipped cure R / D (flagged) | 11.1% / 66.7% | 2.1% / 100.0% | 75.0% / 11.8% | 47.6% / 30.6% |
| pi* (shipped) vs achieved pi | 85.7% vs 88.2% | 97.9% vs 95.9% | 13.6% vs 32.0% | 39.1% vs 33.1% |
| Plain resample R / D (all) | 15.0% / 30.1% | -- / -- | 60.0% / 2.8% | 33.3% / 6.6% |
| Generic retry R / D (all) | 15.0% / 33.6% | -- / -- | 60.0% / 1.9% | 45.5% / 5.7% |
| Best arm vs pass-1 (McNemar p) | select_mpv +8 (p=0.077) | select_mpv -1 (p=1) | replace +8 (p=0.077) | replace_mpv_veto -2 (p=0.87) |
