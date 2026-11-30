# Lung-masked experiment

Primary outcome (external ensemble AUC, lung-masked minus original): -0.017 (-0.035 to +0.001). Pre-registered reading: **inconclusive**.

Greying, internal border specificity drop of the masked ensemble: 0.346. Pre-registered reading: **partly reduced**.

## Masked inputs

| Set | Template masks | Visible, no pneumonia | Visible, pneumonia | Border region visible | Centre region visible |
|---|---|---|---|---|---|
| internal_train | 558 of 4708 | 55.7% | 52.9% | 31.3% | 75.6% |
| internal_val | 58 of 524 | 55.6% | 52.9% | 30.5% | 75.6% |
| internal_test | 52 of 624 | 60.8% | 52.9% | 33.8% | 78.0% |
| external_test | 13 of 484 | 49.0% | 43.2% | 13.7% | 78.6% |

## Outline-only control

| Site | AUC from mask shape alone (95% CI) |
|---|---|
| Internal | 0.884 (0.857 to 0.911) |
| External | 0.551 (0.499 to 0.601) |

## Each arm

| Arm | Model | Site | AUC | Sensitivity | Specificity | T | ECE | ECE scaled |
|---|---|---|---|---|---|---|---|---|
| Original | Ensemble | Internal | 0.992 (0.986 to 0.997) | 0.979 (0.964 to 0.992) | 0.940 (0.910 to 0.970) | 0.87 | 0.054 | 0.054 |
| Original | Ensemble | External | 0.704 (0.658 to 0.747) | 0.698 (0.640 to 0.752) | 0.612 (0.550 to 0.674) | 0.87 | 0.252 | 0.260 |
| Original | Single (seed 0) | Internal | 0.991 (0.984 to 0.996) | 0.985 (0.972 to 0.995) | 0.923 (0.889 to 0.957) | 1.26 | 0.046 | 0.043 |
| Original | Single (seed 0) | External | 0.682 (0.635 to 0.728) | 0.731 (0.678 to 0.785) | 0.554 (0.492 to 0.616) | 1.26 | 0.267 | 0.254 |
| Lung crop | Ensemble | Internal | 0.992 (0.986 to 0.997) | 0.987 (0.974 to 0.997) | 0.927 (0.893 to 0.962) | 0.76 | 0.069 | 0.065 |
| Lung crop | Ensemble | External | 0.712 (0.666 to 0.756) | 0.607 (0.541 to 0.669) | 0.665 (0.607 to 0.723) | 0.76 | 0.257 | 0.283 |
| Lung crop | Single (seed 0) | Internal | 0.992 (0.985 to 0.997) | 0.987 (0.974 to 0.997) | 0.915 (0.876 to 0.949) | 0.92 | 0.073 | 0.072 |
| Lung crop | Single (seed 0) | External | 0.691 (0.644 to 0.736) | 0.665 (0.607 to 0.727) | 0.574 (0.512 to 0.636) | 0.92 | 0.277 | 0.286 |
| Lung masked | Ensemble | Internal | 0.990 (0.984 to 0.996) | 0.985 (0.972 to 0.995) | 0.923 (0.889 to 0.957) | 0.99 | 0.066 | 0.066 |
| Lung masked | Ensemble | External | 0.686 (0.640 to 0.732) | 0.690 (0.632 to 0.748) | 0.574 (0.512 to 0.632) | 0.99 | 0.269 | 0.270 |
| Lung masked | Single (seed 0) | Internal | 0.988 (0.979 to 0.994) | 0.977 (0.962 to 0.990) | 0.915 (0.880 to 0.949) | 1.40 | 0.059 | 0.060 |
| Lung masked | Single (seed 0) | External | 0.673 (0.625 to 0.721) | 0.694 (0.636 to 0.752) | 0.574 (0.512 to 0.632) | 1.40 | 0.310 | 0.295 |

## Lung masked minus original (paired)

| Model | Site | Metric | Original | Lung masked | Difference (95% CI) |
|---|---|---|---|---|---|
| Ensemble | Internal | auc | 0.992 | 0.990 | -0.002 (-0.004 to +0.001) |
| Ensemble | Internal | sensitivity | 0.979 | 0.985 | +0.005 (-0.008 to +0.018) |
| Ensemble | Internal | specificity | 0.940 | 0.923 | -0.017 (-0.034 to -0.004) |
| Ensemble | Internal | ece | 0.054 | 0.066 | +0.012 (+0.006 to +0.019) |
| Ensemble | Internal | ece_scaled | 0.054 | 0.066 | +0.012 (+0.006 to +0.019) |
| Ensemble | External | auc | 0.704 | 0.686 | -0.017 (-0.035 to +0.001) |
| Ensemble | External | sensitivity | 0.698 | 0.690 | -0.008 (-0.045 to +0.029) |
| Ensemble | External | specificity | 0.612 | 0.574 | -0.037 (-0.074 to +0.000) |
| Ensemble | External | ece | 0.252 | 0.269 | +0.017 (-0.007 to +0.045) |
| Ensemble | External | ece_scaled | 0.260 | 0.270 | +0.010 (-0.015 to +0.035) |
| Single (seed 0) | Internal | auc | 0.991 | 0.988 | -0.003 (-0.009 to +0.003) |
| Single (seed 0) | Internal | sensitivity | 0.985 | 0.977 | -0.008 (-0.021 to +0.003) |
| Single (seed 0) | Internal | specificity | 0.923 | 0.915 | -0.009 (-0.030 to +0.013) |
| Single (seed 0) | Internal | ece | 0.046 | 0.059 | +0.013 (+0.002 to +0.023) |
| Single (seed 0) | Internal | ece_scaled | 0.043 | 0.060 | +0.017 (+0.005 to +0.026) |
| Single (seed 0) | External | auc | 0.682 | 0.673 | -0.010 (-0.034 to +0.015) |
| Single (seed 0) | External | sensitivity | 0.731 | 0.694 | -0.037 (-0.083 to +0.004) |
| Single (seed 0) | External | specificity | 0.554 | 0.574 | +0.021 (-0.025 to +0.066) |
| Single (seed 0) | External | ece | 0.267 | 0.310 | +0.044 (+0.010 to +0.072) |
| Single (seed 0) | External | ece_scaled | 0.254 | 0.295 | +0.041 (+0.008 to +0.072) |
| Ensemble | Internal | specificity, border greyed | 0.120 | 0.577 | +0.457 (+0.393 to +0.521) |
| Ensemble | Internal | auc, border greyed | 0.964 | 0.987 | +0.023 (+0.011 to +0.037) |
| Ensemble | Internal | specificity, centre greyed | 0.684 | 0.009 | -0.675 (-0.731 to -0.615) |
| Ensemble | Internal | auc, centre greyed | 0.954 | 0.863 | -0.091 (-0.118 to -0.065) |
| Ensemble | External | specificity, border greyed | 0.306 | 0.417 | +0.112 (+0.066 to +0.161) |
| Ensemble | External | auc, border greyed | 0.676 | 0.672 | -0.004 (-0.026 to +0.019) |
| Ensemble | External | specificity, centre greyed | 0.062 | 0.004 | -0.058 (-0.091 to -0.029) |
| Ensemble | External | auc, centre greyed | 0.609 | 0.543 | -0.066 (-0.132 to -0.002) |
| Detector | Both | Mahalanobis (features) AUROC | 0.944 | 0.943 | -0.001 (-0.017 to +0.014) |
| Detector | Both | Control: brightness only AUROC | 0.936 | 0.751 | -0.184 (-0.214 to -0.155) |

## Lung masked minus lung crop (paired)

| Model | Site | Metric | Lung crop | Lung masked | Difference (95% CI) |
|---|---|---|---|---|---|
| Ensemble | Internal | auc | 0.992 | 0.990 | -0.001 (-0.004 to +0.001) |
| Ensemble | Internal | sensitivity | 0.987 | 0.985 | -0.003 (-0.013 to +0.008) |
| Ensemble | Internal | specificity | 0.927 | 0.923 | -0.004 (-0.026 to +0.017) |
| Ensemble | Internal | ece | 0.069 | 0.066 | -0.003 (-0.011 to +0.003) |
| Ensemble | Internal | ece_scaled | 0.065 | 0.066 | +0.001 (-0.007 to +0.008) |
| Ensemble | External | auc | 0.712 | 0.686 | -0.025 (-0.045 to -0.007) |
| Ensemble | External | sensitivity | 0.607 | 0.690 | +0.083 (+0.041 to +0.120) |
| Ensemble | External | specificity | 0.665 | 0.574 | -0.091 (-0.132 to -0.054) |
| Ensemble | External | ece | 0.257 | 0.269 | +0.013 (-0.016 to +0.047) |
| Ensemble | External | ece_scaled | 0.283 | 0.270 | -0.013 (-0.038 to +0.025) |
| Single (seed 0) | Internal | auc | 0.992 | 0.988 | -0.004 (-0.009 to +0.001) |
| Single (seed 0) | Internal | sensitivity | 0.987 | 0.977 | -0.010 (-0.026 to +0.005) |
| Single (seed 0) | Internal | specificity | 0.915 | 0.915 | +0.000 (-0.021 to +0.021) |
| Single (seed 0) | Internal | ece | 0.073 | 0.059 | -0.013 (-0.022 to -0.003) |
| Single (seed 0) | Internal | ece_scaled | 0.072 | 0.060 | -0.012 (-0.021 to -0.002) |
| Single (seed 0) | External | auc | 0.691 | 0.673 | -0.018 (-0.041 to +0.006) |
| Single (seed 0) | External | sensitivity | 0.665 | 0.694 | +0.029 (-0.008 to +0.066) |
| Single (seed 0) | External | specificity | 0.574 | 0.574 | +0.000 (-0.041 to +0.041) |
| Single (seed 0) | External | ece | 0.277 | 0.310 | +0.033 (+0.006 to +0.062) |
| Single (seed 0) | External | ece_scaled | 0.286 | 0.295 | +0.009 (-0.023 to +0.037) |
| Ensemble | Internal | specificity, border greyed | 0.038 | 0.577 | +0.538 (+0.474 to +0.603) |
| Ensemble | Internal | auc, border greyed | 0.910 | 0.987 | +0.077 (+0.054 to +0.100) |
| Ensemble | Internal | specificity, centre greyed | 0.440 | 0.009 | -0.432 (-0.496 to -0.368) |
| Ensemble | Internal | auc, centre greyed | 0.956 | 0.863 | -0.093 (-0.120 to -0.067) |
| Ensemble | External | specificity, border greyed | 0.062 | 0.417 | +0.355 (+0.293 to +0.417) |
| Ensemble | External | auc, border greyed | 0.680 | 0.672 | -0.008 (-0.045 to +0.029) |
| Ensemble | External | specificity, centre greyed | 0.079 | 0.004 | -0.074 (-0.107 to -0.041) |
| Ensemble | External | auc, centre greyed | 0.623 | 0.543 | -0.080 (-0.141 to -0.020) |
| Detector | Both | Mahalanobis (features) AUROC | 0.913 | 0.943 | +0.030 (+0.012 to +0.049) |
| Detector | Both | Control: brightness only AUROC | 0.873 | 0.751 | -0.122 (-0.152 to -0.093) |

## Specificity drop when greyed (ensemble, within each arm)

| Arm | Site | Greyed | Ungreyed | Greyed spec | Drop (95% CI) |
|---|---|---|---|---|---|
| Original | Internal | border | 0.940 | 0.120 | 0.821 (0.774 to 0.868) |
| Original | Internal | centre | 0.940 | 0.684 | 0.256 (0.196 to 0.321) |
| Original | External | border | 0.612 | 0.306 | 0.306 (0.244 to 0.368) |
| Original | External | centre | 0.612 | 0.062 | 0.550 (0.483 to 0.612) |
| Lung crop | Internal | border | 0.927 | 0.038 | 0.889 (0.850 to 0.927) |
| Lung crop | Internal | centre | 0.927 | 0.440 | 0.487 (0.427 to 0.551) |
| Lung crop | External | border | 0.665 | 0.062 | 0.603 (0.545 to 0.661) |
| Lung crop | External | centre | 0.665 | 0.079 | 0.587 (0.525 to 0.653) |
| Lung masked | Internal | border | 0.923 | 0.577 | 0.346 (0.286 to 0.406) |
| Lung masked | Internal | centre | 0.923 | 0.009 | 0.915 (0.876 to 0.949) |
| Lung masked | External | border | 0.574 | 0.417 | 0.157 (0.112 to 0.207) |
| Lung masked | External | centre | 0.574 | 0.004 | 0.570 (0.504 to 0.632) |

## Per seed

| Arm | Seed | Int AUC | Ext AUC | Ext sens | Ext spec | Int spec | Int spec border | Int spec centre |
|---|---|---|---|---|---|---|---|---|
| Original | 0 | 0.991 | 0.682 | 0.731 | 0.554 | 0.923 | 0.051 | 0.256 |
| Original | 1 | 0.993 | 0.705 | 0.793 | 0.512 | 0.919 | 0.141 | 0.709 |
| Original | 2 | 0.990 | 0.690 | 0.678 | 0.591 | 0.927 | 0.124 | 0.697 |
| Original | 3 | 0.990 | 0.693 | 0.773 | 0.508 | 0.885 | 0.141 | 0.662 |
| Original | 4 | 0.990 | 0.699 | 0.707 | 0.603 | 0.923 | 0.038 | 0.248 |
| Lung crop | 0 | 0.992 | 0.691 | 0.665 | 0.574 | 0.915 | 0.013 | 0.167 |
| Lung crop | 1 | 0.991 | 0.708 | 0.723 | 0.545 | 0.910 | 0.030 | 0.547 |
| Lung crop | 2 | 0.993 | 0.695 | 0.636 | 0.628 | 0.932 | 0.103 | 0.534 |
| Lung crop | 3 | 0.989 | 0.706 | 0.558 | 0.711 | 0.919 | 0.047 | 0.611 |
| Lung crop | 4 | 0.989 | 0.700 | 0.591 | 0.690 | 0.906 | 0.034 | 0.449 |
| Lung masked | 0 | 0.988 | 0.673 | 0.694 | 0.574 | 0.915 | 0.658 | 0.056 |
| Lung masked | 1 | 0.983 | 0.679 | 0.769 | 0.488 | 0.893 | 0.603 | 0.299 |
| Lung masked | 2 | 0.988 | 0.682 | 0.810 | 0.438 | 0.906 | 0.171 | 0.000 |
| Lung masked | 3 | 0.989 | 0.691 | 0.727 | 0.558 | 0.906 | 0.581 | 0.000 |
| Lung masked | 4 | 0.988 | 0.663 | 0.657 | 0.579 | 0.893 | 0.628 | 0.064 |

## Warned images

| Arm | Detector | Internal warned | External warned |
|---|---|---|---|
| Original | Mahalanobis (features) | 5.3% | 63.4% |
| Original | Control: brightness only | 3.2% | 50.6% |
| Lung crop | Mahalanobis (features) | 5.6% | 54.1% |
| Lung crop | Control: brightness only | 3.0% | 31.6% |
| Lung masked | Mahalanobis (features) | 5.0% | 69.2% |
| Lung masked | Control: brightness only | 4.0% | 11.6% |

## External AUC by mask status (descriptive)

| Images | n | Original | Lung crop | Lung masked |
|---|---|---|---|---|
| mask passed | 471 | 0.702 | 0.710 | 0.685 |
| mask failed | 13 | 0.778 | 0.778 | 0.611 |
