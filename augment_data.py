# augment_data.py

import os
import librosa
import numpy as np
import pandas as pd
import soundfile as sf

# ---------------- Configuration ---------------- #
PROCESSED_DIR = "processed_audio"
AUGMENTED_DIR = "augmented_audio"
FEATURE_FILE = "features_augmented.csv"
N_MFCC = 13
SAMPLE_RATE = 16000

os.makedirs(AUGMENTED_DIR, exist_ok=True)

# ---------------- Feature Extraction ---------------- #
def extract_mfcc_features(y, sr, n_mfcc=N_MFCC):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    features = np.concatenate([
        np.mean(mfcc, axis=1),
        np.var(mfcc, axis=1),
        np.mean(delta, axis=1),
        np.var(delta, axis=1),
        np.mean(delta2, axis=1),
        np.var(delta2, axis=1)
    ])

    return features


# ---------------- Data Augmentation ---------------- #
def augment_audio(y, sr):
    """
    Returns a list of augmented audio:
    - Original
    - Pitch shifted (+/- 2 semitones)
    - Time stretched (0.9x, 1.1x)
    """
    augmented = [y]  # original

    # Pitch shifting
    for n_steps in [-2, 2]:
        y_pitch = librosa.effects.pitch_shift(y=y, sr=sr, n_steps=n_steps)
        augmented.append(y_pitch)

    # Time stretching
    for rate in [0.9, 1.1]:
        y_stretch = librosa.effects.time_stretch(y=y, rate=rate)
        augmented.append(y_stretch)

    return augmented


# ---------------- Process All Files ---------------- #
def process_all():
    all_features = []
    all_labels = []

    for file in os.listdir(PROCESSED_DIR):
        if file.endswith(".wav"):
            file_path = os.path.join(PROCESSED_DIR, file)
            print(f"Processing {file}...")

            y, sr = librosa.load(file_path, sr=SAMPLE_RATE)

            augmented_audios = augment_audio(y, sr)

            for idx, y_aug in enumerate(augmented_audios):
                # Extract features
                features = extract_mfcc_features(y_aug, sr)
                all_features.append(features)

                # Extract label safely
                # Example expected format: proc_user1_001.wav
                try:
                    parts = file.replace(".wav", "").split("_")
                    label = parts[1]  # user1
                except:
                    label = "unknown"

                all_labels.append(label)

                # Save augmented audio (optional)
                aug_filename = os.path.join(
                    AUGMENTED_DIR,
                    f"aug{idx}_{file}"
                )
                sf.write(aug_filename, y_aug, sr)

    # Save features CSV
    df = pd.DataFrame(all_features)
    df['label'] = all_labels
    df.to_csv(FEATURE_FILE, index=False)

    print(f"\n✅ Saved augmented features to {FEATURE_FILE}")
    print(f"✅ Total samples: {len(all_features)}")


# ---------------- Run ---------------- #
if __name__ == "__main__":
    process_all()
