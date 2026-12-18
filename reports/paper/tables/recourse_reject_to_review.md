**Recourse Evaluation, Reject to Review**

| Method | Found | Usable | Holds | Usable and holds | Mean change | Levers | ms |
|---|---|---|---|---|---|---|---|
| Hybrid (application) | 62.0% | 62.0% | 38.2% | 23.7% | 0.307 | 1.91 | 95 |
| Proposed, with waiting | 62.0% | 62.0% | 23.1% | 14.3% | 0.217 | 1.57 | 38 |
| Proposed, loan levers only | 57.3% | 57.3% | 24.4% | 14.0% | 0.185 | 1.48 | 23 |
| Ensemble-robust, 5 of 5 | 40.0% | 40.0% | 53.3% | 21.3% | 0.210 | 1.65 | 29 |
| Ensemble-robust, 4 of 5 | 48.7% | 48.7% | 35.6% | 17.3% | 0.189 | 1.53 | 31 |
| Ensemble-robust, with waiting | 46.7% | 46.7% | 47.1% | 22.0% | 0.284 | 1.86 | 58 |
| Proposed, margin 0.2 | 48.3% | 48.3% | 34.5% | 16.7% | 0.206 | 1.68 | 22 |
| Ablation: no margin | 62.7% | 10.0% | 13.3% | 4.3% | 0.148 | 1.40 | 24 |
| Ablation: no plausibility | 84.3% | 53.3% | 20.5% | 13.0% | 0.249 | 1.42 | 26 |
| Random search | 59.7% | 59.7% | 29.6% | 17.7% | 0.269 | 3.00 | 19 |
| Baseline engine | 88.0% | 22.7% | 20.1% | 8.7% | 0.255 | 1.38 | 15 |
| DiCE | 53.3% | 17.7% | 51.9% | 9.7% | 0.444 | 1.83 | 176 |

Found, usable (plausible and past the safety margin), and usable and holds: share of the 300 applicants. Holds: share of the options found that reach the promised band on all five held-out retrained models. Only the hybrid and the rows marked "with waiting" use the waiting lever.
