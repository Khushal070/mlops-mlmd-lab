"""Paths, feature groups and settings shared by prepare_data.py, the notebook and the tests."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "raw" / "online_shoppers_intention.csv"
TRAIN_DIR = DATA_DIR / "train"          # Feb-Sep sessions, with the label
NEW_BATCH_DIR = DATA_DIR / "new_batch"  # Oct-Dec sessions, label removed (what serving would see)

# TFX outputs and the SQLite metadata store. The Docker image points this at /work/pipeline,
# inside the container, because SQLite file locking is unreliable on a Windows folder mounted
# into Docker. The notebook copies the finished store into reports/ so it is kept.
PIPELINE_ROOT = Path(os.environ.get("LAB_PIPELINE_ROOT", ROOT / "pipeline"))
METADATA_PATH = PIPELINE_ROOT / "metadata.sqlite"
CURATED_SCHEMA_DIR = PIPELINE_ROOT / "curated_schema"
SERVING_VALIDATION_DIR = PIPELINE_ROOT / "ServingValidation"
REPORTS_DIR = ROOT / "reports"
README_PATH = ROOT / "README.md"
TRAINER_MODULE = ROOT / "trainer" / "shoppers_trainer.py"

PIPELINE_NAME = "shoppers_mlmd_lab"

# ---- Dataset -------------------------------------------------------------
LABEL = "Revenue"
ALL_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
LAST_TRAIN_MONTH = "Sep"  # months up to and including this one are training data
VISITOR_TYPES = ["New_Visitor", "Other", "Returning_Visitor"]  # values documented by UCI

COUNT_FEATURES = ["Administrative", "Informational", "ProductRelated"]
DURATION_FEATURES = ["Administrative_Duration", "Informational_Duration", "ProductRelated_Duration"]
RATE_FEATURES = ["BounceRates", "ExitRates"]
VALUE_FEATURES = ["PageValues"]
ID_FEATURES = ["OperatingSystems", "Browser", "Region", "TrafficType"]
BINARY_FEATURES = ["Weekend"]
CATEGORICAL_FEATURES = ["Month", "VisitorType"]
SPECIAL_DAY = "SpecialDay"

INT_COLUMNS = COUNT_FEATURES + ID_FEATURES + BINARY_FEATURES + [LABEL]
FLOAT_COLUMNS = DURATION_FEATURES + RATE_FEATURES + VALUE_FEATURES + [SPECIAL_DAY]
STRING_COLUMNS = CATEGORICAL_FEATURES
ALL_COLUMNS = (COUNT_FEATURES + DURATION_FEATURES + RATE_FEATURES + VALUE_FEATURES
               + [SPECIAL_DAY] + CATEGORICAL_FEATURES + ID_FEATURES + BINARY_FEATURES + [LABEL])

# ---- Schema curation (iteration 2) ---------------------------------------
DRIFT_L_INFINITY = {"VisitorType": 0.10}
DRIFT_JSD = {"PageValues": 0.10, "ProductRelated_Duration": 0.10}

# ---- Trainer ---------------------------------------------------------------
# Passed to the Trainer as custom_config, so TFX stores it in ML Metadata with the run.
TRAINER_CONFIG = {
    "label": LABEL,
    "log_features": COUNT_FEATURES + DURATION_FEATURES + VALUE_FEATURES,
    "unit_features": RATE_FEATURES + [SPECIAL_DAY] + BINARY_FEATURES,
    "categorical_features": CATEGORICAL_FEATURES,
    "hidden_units": [32, 16],
    "dropout": 0.2,
    "learning_rate": 0.001,
    "batch_size": 64,
    "epochs": 10,
    "seed": 42,
}
TRAIN_STEPS = 800   # 10 epochs x 80 steps x 64 rows
EVAL_STEPS = 30

# Slices for the Evaluator. Month is left out on purpose: the eval split only has Feb-Sep.
EVAL_SLICES = ["VisitorType", "Weekend"]
