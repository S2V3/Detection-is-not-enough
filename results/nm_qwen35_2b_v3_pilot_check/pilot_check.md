# Pilot report

## Arm train_run: GO

- questions: 200 | accuracy 74.0% (95% CI 67.5%-79.6%)
- answer parsed: 100.0% | sources {'hash_line': 187, 'appended': 13} | '####' appended on 6.5%
- think leaks: 0 | traces with zero equations: 6 | longest prompt 3587 tokens (limit 16384)
- stop reasons: {'answer': 187, 'cap': 10, 'loopguard': 3} (cap 5.0%, loop-guard 1.5%)
- wrong traces: 52 | containing the gold value: 12 (23%)
- failure types: {'WP': 12, 'TR': 4, 'AL': 30, 'SM': 2, 'UNCLASSIFIED': 1, 'CE': 1, 'NR': 2}
- probe: testable 71.6% | P(match|correct) 70.3% (n=222) | P(match|wrong) 0.0% (n=56) | gap 0.70
- speed: 18.0 s/generation | median 267 tokens, p95 742 | projected {'train shard (250 q + ~25% retried)': 1.7, 'test shard (200 q + retries + 1 probe)': 2.1}

| check | value ok? | threshold |
|---|---|---|
| parse_rate | yes | >= 0.98 |
| cap_rate | yes | <= 0.08 |
| think_leaks | yes | <= 0 |
| gold_in_wrong_share | yes | <= 0.25 |
| probe_testable | yes | >= 0.55 |
| probe_fidelity_gap | yes | >= 0.4 |

Wrong traces that contain the gold value (first 5, last 200 chars):
- p1_00024 gold 400, read 64.0: `3 = 96$. / Number of valuable files left = $160 - 96 = 64$. /  / Alternatively, if 3/5 are irrelevant, then 2/5 are valuable. / Number of valuable files = $160 \times \frac{2}{5} = 32 \times 2 = 64$. /  / #### 64`
- p1_00034 gold 5, read 4.92: `$ /  / 6.  **Calculate the amount each person pays:** /     *   Number of friends: 5 /     *   Cost per person: $\$24.60 / 5$ /     *   Calculation: $24.60 \div 5 = 4.92$ /  / Each person will pay $4.92. /  / #### 4.92`
- p1_00051 gold 2, read 4.0: `$5 \times \frac{1}{5} = 1$ kilogram. /  / Finally, we calculate the amount of butter left over. / Remaining butter = Remaining butter - Peanut butter butter / Remaining butter = $5 - 1 = 4$ kilograms. /  / #### 4`
- p1_00090 gold 3, read 19.0: `that eat: 0. /  / **Step 5: Calculate the difference in the number of fish.** / *   Fish in first tank (after eating): $40 - 1 = 39$. / *   Fish in second tank: $20$. / *   Difference = $39 - 20 = 19$. /  / #### 19`
- p1_00098 gold 97, read 107.0: `hursday + Friday + Weekend / Total = $25 + 20 + 22 + 20 + 10 + 10$ /  / Let's add them step-by-step: / *   $25 + 20 = 45$ / *   $45 + 22 = 67$ / *   $67 + 20 = 87$ / *   $87 + 10 = 97$ / *   $97 + 10 = 107$ /  / #### 107`
