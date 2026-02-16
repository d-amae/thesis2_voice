# extract_features.py
import os
import librosa
import numpy as np
import pandas as pd

# ---------------- Configuration ---------------- #
PROCESSED_DIR = "processed_audio"
FEATURE_FILE = "features.csv"
N_MFCC = 13  # Number of MFCC coefficients

# ---------------- Feature Extraction ---------------- #
def extract_mfcc_features(file_path, n_mfcc=N_MFCC):
    """
    Extracts MFCC + delta + delta-delta features and aggregates (mean+variance)
    """
    y, sr = librosa.load(file_path, sr=16000)
    
    # MFCC
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)
    
    # Aggregate: mean + variance per coefficient
    features = np.concatenate([
        np.mean(mfcc, axis=1),
        np.var(mfcc, axis=1),
        np.mean(delta, axis=1),
        np.var(delta, axis=1),
        np.mean(delta2, axis=1),
        np.var(delta2, axis=1)
    ])
    
    return features

# ---------------- Process All Files ---------------- #
def process_all_files():
    all_features = []
    all_labels = []
    
    for file in os.listdir(PROCESSED_DIR):
        if file.endswith(".wav"):
            file_path = os.path.join(PROCESSED_DIR, file)
            features = extract_mfcc_features(file_path)
            all_features.append(features)
            
            # Extract user ID from filename: proc_user<ID>_sample...
            label = file.split("_")[1].replace("user", "") if "user" in file else "unknown"
            all_labels.append(label)
    
    # Save to CSV
    df = pd.DataFrame(all_features)
    df['label'] = all_labels
    df.to_csv(FEATURE_FILE, index=False)
    print(f"Saved features to {FEATURE_FILE}")

if __name__ == "__main__":
    process_all_files()
