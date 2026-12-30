from pathlib import Path
import re

source = Path("train_random_forest.py")
destination = Path("train_xgboost.py")

code = source.read_text()

# Replace model import.
code = code.replace(
    "from sklearn.ensemble import RandomForestRegressor",
    "from xgboost import XGBRegressor"
)

# Replace hyperparameters.
parameters = '''PARAMETERS = {
    "n_estimators": 600,
    "max_depth": 6,
    "learning_rate": 0.03,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "reg_alpha": 0.1,
    "reg_lambda": 2.0,
    "objective": "reg:squarederror",
    "tree_method": "hist",
    "importance_type": "gain",
    "n_jobs": N_JOBS,
    "random_state": RANDOM_STATE,
    "verbosity": 0
}'''

code, count = re.subn(
    r"PARAMETERS\s*=\s*\{.*?\n\}",
    parameters,
    code,
    count=1,
    flags=re.DOTALL
)

if count != 1:
    raise RuntimeError(
        "Could not replace model parameters"
    )

# Replace model names, output paths and figure names.
replacements = [
    ("RandomForestRegressor", "XGBRegressor"),
    ("RANDOM FOREST", "XGBOOST"),
    ("Random Forest", "XGBoost"),
    ("Random_Forest", "XGBoost"),
    ("random_forest", "xgboost"),
    ("rf_", "xgb_"),
    ("Impurity-based importance", "Gain-based importance"),
    (
        "Impurity importance is not causal importance",
        "Gain-based importance is not causal importance"
    )
]

for old, new in replacements:
    code = code.replace(old, new)

# Confirm that the generated script is valid Python.
compile(code, str(destination), "exec")

if destination.exists():
    raise FileExistsError(
        f"{destination} already exists. "
        "Rename or remove it before regenerating."
    )

destination.write_text(code)

print("=" * 70)
print("XGBOOST TRAINING SCRIPT CREATED")
print("=" * 70)
print("Source:", source)
print("Destination:", destination)
print("Python syntax: PASSED")
print("Random Forest script preserved")
