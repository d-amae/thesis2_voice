# prepare_dataset.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import os

# ---------------- Configuration ---------------- #
FEATURE_FILE = "features.csv"  # CSV from Part 4
OUTPUT_DIR = "dataset"
TRAIN_RATIO = 0.7
VALID_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------- Load Features ---------------- #
df = pd.read_csv(FEATURE_FILE)
X = df.drop(columns=["label"]).values
y = df["label"].values

# ---------------- Normalize Features ---------------- #
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Save scaler for later use (optional)
import joblib
joblib.dump(scaler, os.path.join(OUTPUT_DIR, "scaler.pkl"))

# ---------------- Train/Validation/Test Split ---------------- #
# First split train + temp (val+test)
X_train, X_temp, y_train, y_temp = train_test_split(
    X_scaled, y, train_size=TRAIN_RATIO, random_state=RANDOM_STATE, stratify=y
)

# Then split temp into validation and test
val_ratio_adjusted = VALID_RATIO / (VALID_RATIO + TEST_RATIO)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, train_size=val_ratio_adjusted, random_state=RANDOM_STATE, stratify=y_temp
)

# ---------------- Save Split Datasets ---------------- #
np.save(os.path.join(OUTPUT_DIR, "X_train.npy"), X_train)
np.save(os.path.join(OUTPUT_DIR, "y_train.npy"), y_train)
np.save(os.path.join(OUTPUT_DIR, "X_val.npy"), X_val)
np.save(os.path.join(OUTPUT_DIR, "y_val.npy"), y_val)
np.save(os.path.join(OUTPUT_DIR, "X_test.npy"), X_test)
np.save(os.path.join(OUTPUT_DIR, "y_test.npy"), y_test)

print(f"Dataset prepared and saved in '{OUTPUT_DIR}/'")
print(f"Train: {X_train.shape[0]} samples")
print(f"Validation: {X_val.shape[0]} samples")
print(f"Test: {X_test.shape[0]} samples")
