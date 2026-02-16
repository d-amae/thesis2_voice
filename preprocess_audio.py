# preprocess_audio.py
import os
import numpy as np
import librosa
import soundfile as sf
import torch

# ---------------- Configuration ---------------- #
RAW_DIR = "raw_audio"
PROCESSED_DIR = "processed_audio"
os.makedirs(PROCESSED_DIR, exist_ok=True)

SAMPLE_RATE = 16000

# ---------------- Noise Reduction ---------------- #
def spectral_subtraction(y, sr, noise_frames=5):
    stft = librosa.stft(y)
    magnitude, phase = np.abs(stft), np.angle(stft)
    noise_mag = np.mean(magnitude[:, :noise_frames], axis=1, keepdims=True)
    magnitude_denoised = np.maximum(magnitude - noise_mag, 0.0)
    stft_denoised = magnitude_denoised * np.exp(1j * phase)
    y_denoised = librosa.istft(stft_denoised)
    return y_denoised

# ---------------- Voice Activity Detection ---------------- #
def vad_process(y, sr):
    """
    Removes silent or non-speech frames using Silero VAD.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load Silero VAD model from Torch Hub
    model, utils = torch.hub.load(
        repo_or_dir='snakers4/silero-vad',
        model='silero_vad',
        force_reload=False,
        onnx=False
    )
    get_speech_timestamps, _, _, _, _ = utils

    # Convert audio to float32 tensor
    audio_tensor = torch.from_numpy(y).float()

    # Get speech timestamps (list of dicts with 'start' and 'end')
    speech_timestamps = get_speech_timestamps(audio_tensor, model, sampling_rate=sr)

    # Concatenate all voiced segments
    voiced_samples = []
    for ts in speech_timestamps:
        start, end = ts['start'], ts['end']
        voiced_samples.append(y[start:end])
    
    if voiced_samples:
        y_voiced = np.concatenate(voiced_samples)
    else:
        y_voiced = np.array([], dtype=np.float32)

    return y_voiced

# ---------------- Process All Files ---------------- #
def preprocess_all():
    for file in os.listdir(RAW_DIR):
        if file.endswith(".wav"):
            file_path = os.path.join(RAW_DIR, file)
            print(f"Processing {file}...")

            y, sr = librosa.load(file_path, sr=SAMPLE_RATE)

            # Noise reduction
            y_denoised = spectral_subtraction(y, sr)

            # Voice Activity Detection
            y_clean = vad_process(y_denoised, sr)

            # Skip empty files
            if y_clean.size == 0:
                print(f"No speech detected in {file}, skipping.\n")
                continue

            # Save processed audio
            processed_path = os.path.join(PROCESSED_DIR, f"proc_{file}")
            sf.write(processed_path, y_clean, sr)
            print(f"Saved processed file: {processed_path}\n")

if __name__ == "__main__":
    preprocess_all()
