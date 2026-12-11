# Pilot report

## Arm train_run: GO

- questions: 200 | accuracy 91.5% (95% CI 86.8%-94.6%)
- answer parsed: 100.0% | sources {'hash_line': 196, 'appended': 4} | '####' appended on 2.0%
- think leaks: 0 | traces with zero equations: 2 | longest prompt 3253 tokens (limit 16384)
- stop reasons: {'answer': 196, 'loopguard': 1, 'cap': 3} (cap 1.5%, loop-guard 0.5%)
- wrong traces: 17 | containing the gold value: 3 (18%)
- failure types: {'AL': 11, 'SM': 2, 'UNCLASSIFIED': 1, 'TR': 1, 'WP': 2}
- probe: testable 82.0% | P(match|correct) 73.1% (n=294) | P(match|wrong) 0.0% (n=24) | gap 0.73
- speed: 21.2 s/generation | median 231 tokens, p95 478 | projected {'train shard (250 q + ~25% retried)': 2.0, 'test shard (200 q + retries + 1 probe)': 2.5}

| check | value ok? | threshold |
|---|---|---|
| parse_rate | yes | >= 0.98 |
| cap_rate | yes | <= 0.03 |
| think_leaks | yes | <= 0 |
| gold_in_wrong_share | yes | <= 0.25 |
| probe_testable | yes | >= 0.55 |
| probe_fidelity_gap | yes | >= 0.4 |

Wrong traces that contain the gold value (first 5, last 200 chars):
- p1_00283 gold 20, read 36.0: ` total expense. / Total cost = Cost of strawberries + Cost of raspberries + Cost of heavy cream / Total cost = $\$12.00 + \$20.00 + \$4.00$ / $12 + 20 = 32$ / $32 + 4 = 36$ /  / The total cost is $36.00. /  / #### 36`
- p1_00287 gold 2, read 2.2: `llons. / *   Gas used = $12 - 2 = 10$ gallons. /  / Finally, calculate the fuel consumption rate (miles per gallon). / Rate = Total Distance / Total Gas Used / Rate = $22 / 10 = 2.2$ miles per gallon. /  / #### 2.2`
- p1_00343 gold 30, read 2.0: `ouble check the calculation. / Sam rate: 1/10 widget/min. / Jack rate: 1/30 widget/min. / Combined rate: 4/30 = 2/15 widgets/min. / Time together: 4 hours = 240 mins. / Widgets together: $240 \times (2/1 / #### 2`
