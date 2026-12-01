"""Every path, constant and fixed choice in one place.

Anything that could change a reported number lives here, so it can be read (and defended)
without hunting through the code. All of these were fixed before any test set was scored.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
FIGURE_DIR = RESULTS_DIR / "figures"
PREDICTION_DIR = RESULTS_DIR / "predictions"

# --- Data -------------------------------------------------------------------------------
IMAGE_SIZE = 128  # largest size at which both datasets fit comfortably on an 8 GB Mac
CHEST_PNEUMONIA_INDEX = 6  # verified against medmnist.INFO at run time (see data.py)
EXTERNAL_NEGATIVES_PER_POSITIVE = 1  # external subsets: 1 "no finding" image per pneumonia
DATA_SEED = 2026  # which "no finding" images get sampled; never changed

# --- Model and training -----------------------------------------------------------------
ENSEMBLE_SEEDS = (0, 1, 2, 3, 4)
BASELINE_SEED = 0  # the "single model" in the report is always this one, decided in advance
STAGE_DROPOUT = 0.1  # channel dropout after each residual stage (used for MC dropout)
HEAD_DROPOUT = 0.2  # dropout before the final linear layer
EPOCHS = 10
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

# --- Evaluation -------------------------------------------------------------------------
TARGET_SENSITIVITY = 0.95
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 0
ECE_BINS = 15
MC_DROPOUT_PASSES = 30
MC_DROPOUT_SEED = 123
REFERRAL_BUDGET = 0.10  # deployable rule: refer the 10% least certain internal-val cases
SHIFT_WARNING_PERCENTILE = 95  # warn above this percentile of internal-val shift scores
PRIMARY_UNCERTAINTY = "ensemble_entropy"  # pre-declared; others are reported alongside
PRIMARY_SHIFT_SCORE = "mahalanobis"  # pre-declared; others are reported alongside

# --- Adaptation -------------------------------------------------------------------------
LABEL_BUDGETS = (50, 200, 1000)
ADAPT_DRAWS = (0, 1, 2, 3, 4)  # independent random labelled subsets for each budget
REFERENCE_DRAWS = (0, 1, 2)  # training seeds for the "every pool label" reference
ADAPT_EPOCHS = 10
ADAPT_LEARNING_RATE = 3e-5  # smaller than from-scratch: adjust the model, don't overwrite it
ADAPT_FOLDS = 5  # cross-fitting folds used to pick the threshold from the labelled images

# --- Shortcut experiment: lungs-only inputs -----------------------------------------------
# Written on 2026-11-30, before any lung mask or lungs-only model existed. See docs/PREREGISTRATION.md.
LUNG_PRIMARY_OUTCOME = "external_test ROC-AUC, 5-model ensemble, lungs-only minus original"
LUNG_PRIMARY_SYSTEM = "ensemble"
LUNG_MASK_THRESHOLD = 0.5  # segmentation probability above which a pixel is lung
LUNG_BOX_MARGIN = 0.05  # added to each side of the box around both lungs (fraction of its side)
LUNG_MIN_ONE_AREA = 0.02  # a mask fails if either lung covers less of the image than this
LUNG_MIN_TOTAL_AREA = 0.08  # ... or both together less than this
LUNG_MAX_TOTAL_AREA = 0.70  # ... or more than this
LUNG_REVIEW_PER_SET = 40  # random masks per set to inspect by eye
GREY_BORDER = 18  # pixels per side at 128 px: Level 1's 32 of 224, about 49% of the area

# Lung-masked experiment (docs/PREREGISTRATION_MASKED.md). Fixed before building or scoring.
MASKED_DILATION = 5          # pixels at 128 px, square window of side 2 * 5 + 1
MASKED_FILL = 114            # uint8 value outside the dilated mask, about the ImageNet mean
MASKED_TEMPLATE_VOTE = 0.5   # failed masks: pixels that are lung in this share of good train masks
MASKED_OUTLINE_SIZE = 32     # outline-only control: mask averaged down to this size
MASKED_COLLAPSE = 0.50       # internal specificity drop with border greyed: "still collapses"
MASKED_NO_COLLAPSE = 0.10    # drop at or below this: "no longer collapses"

# Grad-CAM attention check (exploratory, added after all other results had been seen).
ATTENTION_FLAG_PERCENTILE = 95  # flag outside-lung share above this percentile of internal val
