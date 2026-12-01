# Grad-CAM attention outside the lungs (exploratory)

Original 5-model ensemble. Flag: outside share above 0.734, the 95th percentile of internal validation.

| Set | Scored (mask passed) | Median attention outside lungs | Median image area outside lungs | Flagged | Error rate, flagged | Error rate, not flagged |
|---|---|---|---|---|---|---|
| internal_val | 349 of 524 | 45.8% | 46.3% | 18 (5.2%) | 0.0% | 5.1% |
| internal_test | 472 of 624 | 45.7% | 41.5% | 41 (8.7%) | 4.9% | 4.4% |
| external_test | 455 of 484 | 61.4% | 54.4% | 95 (20.9%) | 32.6% | 36.1% |
