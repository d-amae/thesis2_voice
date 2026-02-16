# train_model.py
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib
import os

# ---------------- Configuration ---------------- #
DATASET_DIR = "dataset"
MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)

# ---------------- Load Dataset ---------------- #
X_train = np.load(f"{DATASET_DIR}/X_train.npy")
y_train = np.load(f"{DATASET_DIR}/y_train.npy", allow_pickle=True)
X_val = np.load(f"{DATASET_DIR}/X_val.npy")
y_val = np.load(f"{DATASET_DIR}/y_val.npy", allow_pickle=True)
X_test = np.load(f"{DATASET_DIR}/X_test.npy")
y_test = np.load(f"{DATASET_DIR}/y_test.npy", allow_pickle=True)

# ---------------- Train Classifier ---------------- #
clf = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    random_state=42
)
clf.fit(X_train, y_train)

# ---------------- Validation Accuracy ---------------- #
y_val_pred = clf.predict(X_val)
accuracy = accuracy_score(y_val, y_val_pred)
print(f"Validation Accuracy: {accuracy*100:.2f}%")

# ---------------- Test Evaluation ---------------- #
y_test_pred = clf.predict(X_test)
accuracy_test = accuracy_score(y_test, y_test_pred)
print(f"Test Accuracy: {accuracy_test*100:.2f}%")

# ---------------- Compute FAR / FRR / EER ---------------- #
def compute_far_frr_eer(y_true, y_pred):
    # Confusion matrix
    labels = np.unique(y_true)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    
    # FAR & FRR per class
    far_list, frr_list = [], []
    for i in range(len(labels)):
        tp = cm[i, i]
        fn = np.sum(cm[i, :]) - tp
        fp = np.sum(cm[:, i]) - tp
        tn = np.sum(cm) - (tp + fn + fp)
        
        far = fp / (fp + tn + 1e-6)
        frr = fn / (tp + fn + 1e-6)
        far_list.append(far)
        frr_list.append(frr)
    
    # Average FAR and FRR
    FAR = np.mean(far_list)
    FRR = np.mean(frr_list)
    
    # Approximate EER where FAR ~= FRR
    EER = (FAR + FRR) / 2
    return FAR, FRR, EER

FAR, FRR, EER = compute_far_frr_eer(y_test, y_test_pred)
print(f"FAR: {FAR*100:.2f}%")
print(f"FRR: {FRR*100:.2f}%")
print(f"EER: {EER*100:.2f}%")

# ---------------- Save Model ---------------- #
joblib.dump(clf, os.path.join(MODEL_DIR, "rf_speech_model.pkl"))
print(f"Trained model saved to '{MODEL_DIR}/rf_speech_model.pkl'")
