"""Project-wide constants: seed, paths and column roles.

Every notebook and module imports from here, so these values have a single source.
"""

from pathlib import Path

# Fixed random seed, required by the project brief for exact reproducibility.
SEED = 42

# Paths
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "raw" / "ai4i2020.csv"
FIGURES_DIR = ROOT / "figures"
# Local, git-ignored: course report and files handed to teammates (never committed).
REPORT_DIR = ROOT / "report"
HANDOFF_DIR = REPORT_DIR / "handoff"

# SHA-256 of the raw CSV as downloaded from UCI on 2026-12-20.
RAW_SHA256 = "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"
RAW_SHAPE = (10_000, 14)

# Column roles
ID_COLUMNS = ["UDI", "Product ID"]
TARGET = "Machine failure"

# The five failure-mode flags define the target itself and are unknown at
# prediction time. Feeding them to a model leaks the answer.
LEAKAGE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]

CATEGORICAL_FEATURES = ["Type"]
NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Columns that must never reach a model.
EXCLUDED_COLUMNS = ID_COLUMNS + LEAKAGE_COLUMNS

EXPECTED_COLUMNS = ID_COLUMNS + FEATURES + [TARGET] + LEAKAGE_COLUMNS

# Engineered features (step 3), computed inside the pipeline by pm.features.
POWER = "Power [W]"
TEMP_DIFF = "Temperature difference [K]"
ENGINEERED_FEATURES = [POWER, TEMP_DIFF]

# Train/test split and cross-validation
TEST_SIZE = 0.20
CV_FOLDS = 5
