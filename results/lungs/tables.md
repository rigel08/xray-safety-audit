# Lungs-only experiment

Primary outcome: external_test ROC-AUC, 5-model ensemble, lungs-only minus original: +0.008 (-0.009 to +0.025). Pre-registered reading: **inconclusive**.

## Masks

| Set | Images | Failed | Failed, negatives | Failed, pneumonia |
|---|---|---|---|---|
| internal_train | 4708 | 558 (11.9%) | 2 (0.2%) | 556 (15.9%) |
| internal_val | 524 | 58 (11.1%) | 0 (0.0%) | 58 (14.9%) |
| internal_test | 624 | 52 (8.3%) | 1 (0.4%) | 51 (13.1%) |
| external_test | 484 | 13 (2.7%) | 4 (1.7%) | 9 (3.7%) |

## Paired comparison

| Model | Site | Metric | Original | Lungs only | Difference (95% CI) |
|---|---|---|---|---|---|
| Ensemble | Internal | auc | 0.992 | 0.992 | -0.000 (-0.002 to +0.001) |
| Ensemble | Internal | sensitivity | 0.979 | 0.987 | +0.008 (+0.000 to +0.018) |
| Ensemble | Internal | specificity | 0.940 | 0.927 | -0.013 (-0.030 to +0.004) |
| Ensemble | Internal | ece | 0.054 | 0.069 | +0.015 (+0.011 to +0.021) |
| Ensemble | Internal | ece_scaled | 0.054 | 0.065 | +0.012 (+0.007 to +0.018) |
| Ensemble | External | auc | 0.704 | 0.712 | +0.008 (-0.009 to +0.025) |
| Ensemble | External | sensitivity | 0.698 | 0.607 | -0.091 (-0.128 to -0.054) |
| Ensemble | External | specificity | 0.612 | 0.665 | +0.054 (+0.025 to +0.091) |
| Ensemble | External | ece | 0.252 | 0.257 | +0.004 (-0.024 to +0.032) |
| Ensemble | External | ece_scaled | 0.260 | 0.283 | +0.023 (-0.009 to +0.044) |
| Single (seed 0) | Internal | auc | 0.991 | 0.992 | +0.001 (-0.001 to +0.003) |
| Single (seed 0) | Internal | sensitivity | 0.985 | 0.987 | +0.003 (-0.010 to +0.015) |
| Single (seed 0) | Internal | specificity | 0.923 | 0.915 | -0.009 (-0.030 to +0.013) |
| Single (seed 0) | Internal | ece | 0.046 | 0.073 | +0.026 (+0.015 to +0.035) |
| Single (seed 0) | Internal | ece_scaled | 0.043 | 0.072 | +0.029 (+0.018 to +0.036) |
| Single (seed 0) | External | auc | 0.682 | 0.691 | +0.008 (-0.015 to +0.031) |
| Single (seed 0) | External | sensitivity | 0.731 | 0.665 | -0.066 (-0.112 to -0.025) |
| Single (seed 0) | External | specificity | 0.554 | 0.574 | +0.021 (-0.021 to +0.062) |
| Single (seed 0) | External | ece | 0.267 | 0.277 | +0.010 (-0.022 to +0.035) |
| Single (seed 0) | External | ece_scaled | 0.254 | 0.286 | +0.032 (+0.000 to +0.063) |

## Each arm with its own intervals

| Arm | Model | Site | AUC | Sensitivity | Specificity | T | ECE | ECE scaled |
|---|---|---|---|---|---|---|---|---|
| Original | Ensemble | Internal | 0.992 (0.986 to 0.997) | 0.979 (0.964 to 0.992) | 0.940 (0.910 to 0.970) | 0.87 | 0.054 | 0.054 |
| Original | Ensemble | External | 0.704 (0.658 to 0.747) | 0.698 (0.640 to 0.752) | 0.612 (0.550 to 0.674) | 0.87 | 0.252 | 0.260 |
| Original | Single (seed 0) | Internal | 0.991 (0.984 to 0.996) | 0.985 (0.972 to 0.995) | 0.923 (0.889 to 0.957) | 1.26 | 0.046 | 0.043 |
| Original | Single (seed 0) | External | 0.682 (0.635 to 0.728) | 0.731 (0.678 to 0.785) | 0.554 (0.492 to 0.616) | 1.26 | 0.267 | 0.254 |
| Lungs only | Ensemble | Internal | 0.992 (0.986 to 0.997) | 0.987 (0.974 to 0.997) | 0.927 (0.893 to 0.962) | 0.76 | 0.069 | 0.065 |
| Lungs only | Ensemble | External | 0.712 (0.666 to 0.756) | 0.607 (0.541 to 0.669) | 0.665 (0.607 to 0.723) | 0.76 | 0.257 | 0.283 |
| Lungs only | Single (seed 0) | Internal | 0.992 (0.985 to 0.997) | 0.987 (0.974 to 0.997) | 0.915 (0.876 to 0.949) | 0.92 | 0.073 | 0.072 |
| Lungs only | Single (seed 0) | External | 0.691 (0.644 to 0.736) | 0.665 (0.607 to 0.727) | 0.574 (0.512 to 0.636) | 0.92 | 0.277 | 0.286 |

## Per seed

| Seed | Int AUC orig | Int AUC lungs | Ext AUC orig | Ext AUC lungs | Ext sens orig | Ext sens lungs | Ext spec orig | Ext spec lungs |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.991 | 0.992 | 0.682 | 0.691 | 0.731 | 0.665 | 0.554 | 0.574 |
| 1 | 0.993 | 0.991 | 0.705 | 0.708 | 0.793 | 0.723 | 0.512 | 0.545 |
| 2 | 0.990 | 0.993 | 0.690 | 0.695 | 0.678 | 0.636 | 0.591 | 0.628 |
| 3 | 0.990 | 0.989 | 0.693 | 0.706 | 0.773 | 0.558 | 0.508 | 0.711 |
| 4 | 0.990 | 0.989 | 0.699 | 0.700 | 0.707 | 0.591 | 0.603 | 0.690 |

## Greying test

| Arm | Model | Site | Greyed | AUC | Sensitivity | Specificity |
|---|---|---|---|---|---|---|
| Original | seed_0 | Internal | none | 0.991 | 0.985 | 0.923 |
| Original | seed_0 | Internal | border | 0.939 | 1.000 | 0.051 |
| Original | seed_0 | Internal | centre | 0.950 | 1.000 | 0.256 |
| Original | seed_0 | External | none | 0.682 | 0.731 | 0.554 |
| Original | seed_0 | External | border | 0.634 | 0.988 | 0.074 |
| Original | seed_0 | External | centre | 0.591 | 1.000 | 0.000 |
| Original | seed_1 | Internal | none | 0.993 | 0.990 | 0.919 |
| Original | seed_1 | Internal | border | 0.962 | 1.000 | 0.141 |
| Original | seed_1 | Internal | centre | 0.941 | 0.946 | 0.709 |
| Original | seed_1 | External | none | 0.705 | 0.793 | 0.512 |
| Original | seed_1 | External | border | 0.640 | 0.897 | 0.219 |
| Original | seed_1 | External | centre | 0.573 | 0.793 | 0.289 |
| Original | seed_2 | Internal | none | 0.990 | 0.987 | 0.927 |
| Original | seed_2 | Internal | border | 0.915 | 1.000 | 0.124 |
| Original | seed_2 | Internal | centre | 0.944 | 0.974 | 0.697 |
| Original | seed_2 | External | none | 0.690 | 0.678 | 0.591 |
| Original | seed_2 | External | border | 0.670 | 0.831 | 0.347 |
| Original | seed_2 | External | centre | 0.630 | 0.901 | 0.182 |
| Original | seed_3 | Internal | none | 0.990 | 0.987 | 0.885 |
| Original | seed_3 | Internal | border | 0.921 | 1.000 | 0.141 |
| Original | seed_3 | Internal | centre | 0.923 | 0.936 | 0.662 |
| Original | seed_3 | External | none | 0.693 | 0.773 | 0.508 |
| Original | seed_3 | External | border | 0.661 | 0.880 | 0.281 |
| Original | seed_3 | External | centre | 0.603 | 0.926 | 0.128 |
| Original | seed_4 | Internal | none | 0.990 | 0.985 | 0.923 |
| Original | seed_4 | Internal | border | 0.931 | 1.000 | 0.038 |
| Original | seed_4 | Internal | centre | 0.910 | 0.997 | 0.248 |
| Original | seed_4 | External | none | 0.699 | 0.707 | 0.603 |
| Original | seed_4 | External | border | 0.678 | 0.893 | 0.264 |
| Original | seed_4 | External | centre | 0.621 | 1.000 | 0.004 |
| Original | ensemble | Internal | none | 0.992 | 0.979 | 0.940 |
| Original | ensemble | Internal | border | 0.964 | 1.000 | 0.120 |
| Original | ensemble | Internal | centre | 0.954 | 0.967 | 0.684 |
| Original | ensemble | External | none | 0.704 | 0.698 | 0.612 |
| Original | ensemble | External | border | 0.676 | 0.876 | 0.306 |
| Original | ensemble | External | centre | 0.609 | 0.955 | 0.062 |
| Lungs only | seed_0 | Internal | none | 0.992 | 0.987 | 0.915 |
| Lungs only | seed_0 | Internal | border | 0.968 | 1.000 | 0.013 |
| Lungs only | seed_0 | Internal | centre | 0.934 | 0.997 | 0.167 |
| Lungs only | seed_0 | External | none | 0.691 | 0.665 | 0.574 |
| Lungs only | seed_0 | External | border | 0.664 | 1.000 | 0.000 |
| Lungs only | seed_0 | External | centre | 0.633 | 1.000 | 0.029 |
| Lungs only | seed_1 | Internal | none | 0.991 | 0.990 | 0.910 |
| Lungs only | seed_1 | Internal | border | 0.909 | 1.000 | 0.030 |
| Lungs only | seed_1 | Internal | centre | 0.934 | 0.964 | 0.547 |
| Lungs only | seed_1 | External | none | 0.708 | 0.723 | 0.545 |
| Lungs only | seed_1 | External | border | 0.652 | 0.996 | 0.017 |
| Lungs only | seed_1 | External | centre | 0.595 | 0.979 | 0.099 |
| Lungs only | seed_2 | Internal | none | 0.993 | 0.972 | 0.932 |
| Lungs only | seed_2 | Internal | border | 0.925 | 1.000 | 0.103 |
| Lungs only | seed_2 | Internal | centre | 0.946 | 0.972 | 0.534 |
| Lungs only | seed_2 | External | none | 0.695 | 0.636 | 0.628 |
| Lungs only | seed_2 | External | border | 0.692 | 0.971 | 0.136 |
| Lungs only | seed_2 | External | centre | 0.602 | 0.959 | 0.132 |
| Lungs only | seed_3 | Internal | none | 0.989 | 0.977 | 0.919 |
| Lungs only | seed_3 | Internal | border | 0.741 | 1.000 | 0.047 |
| Lungs only | seed_3 | Internal | centre | 0.939 | 0.959 | 0.611 |
| Lungs only | seed_3 | External | none | 0.706 | 0.558 | 0.711 |
| Lungs only | seed_3 | External | border | 0.699 | 0.963 | 0.107 |
| Lungs only | seed_3 | External | centre | 0.626 | 0.781 | 0.393 |
| Lungs only | seed_4 | Internal | none | 0.989 | 0.990 | 0.906 |
| Lungs only | seed_4 | Internal | border | 0.879 | 1.000 | 0.034 |
| Lungs only | seed_4 | Internal | centre | 0.935 | 0.979 | 0.449 |
| Lungs only | seed_4 | External | none | 0.700 | 0.591 | 0.690 |
| Lungs only | seed_4 | External | border | 0.656 | 0.979 | 0.062 |
| Lungs only | seed_4 | External | centre | 0.614 | 0.979 | 0.083 |
| Lungs only | ensemble | Internal | none | 0.992 | 0.987 | 0.927 |
| Lungs only | ensemble | Internal | border | 0.910 | 1.000 | 0.038 |
| Lungs only | ensemble | Internal | centre | 0.956 | 0.987 | 0.440 |
| Lungs only | ensemble | External | none | 0.712 | 0.607 | 0.665 |
| Lungs only | ensemble | External | border | 0.680 | 0.971 | 0.062 |
| Lungs only | ensemble | External | centre | 0.623 | 0.988 | 0.079 |

## Greying, paired difference (ensemble)

| Site | Greyed | Metric | Original | Lungs only | Difference (95% CI) |
|---|---|---|---|---|---|
| Internal | border | specificity | 0.120 | 0.038 | -0.081 (-0.115 to -0.047) |
| Internal | border | auc | 0.964 | 0.910 | -0.054 (-0.071 to -0.037) |
| Internal | centre | specificity | 0.684 | 0.440 | -0.244 (-0.299 to -0.188) |
| Internal | centre | auc | 0.954 | 0.956 | +0.002 (-0.006 to +0.010) |
| External | border | specificity | 0.306 | 0.062 | -0.244 (-0.298 to -0.190) |
| External | border | auc | 0.676 | 0.680 | +0.004 (-0.029 to +0.039) |
| External | centre | specificity | 0.062 | 0.079 | +0.017 (-0.021 to +0.054) |
| External | centre | auc | 0.609 | 0.623 | +0.014 (-0.026 to +0.053) |

## Shift detection

| Detector | AUROC original | AUROC lungs | Difference (95% CI) | Warned int orig / lungs | Warned ext orig / lungs |
|---|---|---|---|---|---|
| Mahalanobis (features) | 0.944 | 0.913 | -0.031 (-0.044 to -0.018) | 5.3% / 5.6% | 63.4% / 54.1% |
| Control: brightness only | 0.936 | 0.873 | -0.062 (-0.080 to -0.046) | 3.2% / 3.0% | 50.6% / 31.6% |

## External AUC by mask status (descriptive)

| Images | n | Original | Lungs only |
|---|---|---|---|
| mask passed | 471 | 0.702 | 0.710 |
| mask failed | 13 | 0.778 | 0.778 |
