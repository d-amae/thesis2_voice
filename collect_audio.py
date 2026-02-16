# collect_audio.py
import sounddevice as sd
import soundfile as sf
import os
from datetime import datetime
import random

# ---------------- Configuration ---------------- #
SAMPLE_RATE = 16000  # 16 kHz
DURATION = 3         # seconds per recording (adjust to your passphrase length)
OUTPUT_DIR = "raw_audio"
SAMPLES_PER_USER = 5  # set 100+ in real system
PASS_PHRASE_WORDS = 3  # number of words in random passphrase

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs("user_passphrases", exist_ok=True)

# ---------------- Helper Functions ---------------- #
def random_passphrase(length=3):
    word_list = [
        "alpha", "bravo", "charlie", "delta", "echo", "foxtrot",
        "golf", "hotel", "india", "juliet", "kilo", "lima", "mike",
        "november", "oscar", "papa", "quebec", "romeo", "sierra",
        "tango", "uniform", "victor", "whiskey", "xray", "yankee", "zulu"
    ]
    return ' '.join(random.choices(word_list, k=length))

def record_sample(user_id, sample_num, passphrase):
    print(f"\nRecording sample {sample_num + 1} for User {user_id}...")
    print(f"Please say your passphrase: '{passphrase}'")
    recording = sd.rec(int(DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1)
    sd.wait()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{OUTPUT_DIR}/user{user_id}_sample{sample_num}_{timestamp}.wav"
    sf.write(filename, recording, SAMPLE_RATE)
    print(f"Saved: {filename}")
    return filename

# ---------------- Main ---------------- #
if __name__ == "__main__":
    user_id = input("Enter User ID: ")
    passphrase = random_passphrase(PASS_PHRASE_WORDS)
    
    # Save passphrase to a file for reference
    with open(f"user_passphrases/user{user_id}_passphrase.txt", "w") as f:
        f.write(passphrase)
    
    print(f"\nAssigned passphrase for User {user_id}: '{passphrase}'")
    
    for i in range(SAMPLES_PER_USER):
        record_sample(user_id, i, passphrase)
