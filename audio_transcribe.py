from pathlib import Path
from faster_whisper import WhisperModel
from deep_translator import GoogleTranslator
import time

# -----------------------------
# Configuration
# -----------------------------
audio_file = "audio2.mp3"

languages = {
    "en": "English",
    "hi": "Hindi",
    "te": "Telugu",
    "ta": "Tamil",
    "kn": "Kannada",
    "ml": "Malayalam",
    "mr": "Marathi",
    "bn": "Bengali",
    "gu": "Gujarati",
    "pa": "Punjabi",
    "or": "Odia"
}

# -----------------------------
# Transcribe Audio
# -----------------------------
print("Transcribing audio...")

model = WhisperModel("base", device="cpu", compute_type="int8")
segments, info = model.transcribe(audio_file)

transcript = " ".join(segment.text.strip() for segment in segments)

base_name = Path(audio_file).stem

# Save English transcript
with open(f"{base_name}_en.txt", "w", encoding="utf-8") as f:
    f.write(transcript)

print("Saved English transcript.")

# -----------------------------
# Function to split large text
# -----------------------------
def chunk_text(text, size=4000):
    return [text[i:i + size] for i in range(0, len(text), size)]

chunks = chunk_text(transcript)

# -----------------------------
# Translate
# -----------------------------
for code, language in languages.items():

    # English already saved
    if code == "en":
        continue

    print(f"Translating to {language}...")

    translator = GoogleTranslator(source="en", target=code)

    translated_chunks = []

    for chunk in chunks:
        translated_chunks.append(translator.translate(chunk))
        time.sleep(1)  # Avoid rate limiting

    translated_text = "\n".join(translated_chunks)

    with open(f"{base_name}_{code}.txt", "w", encoding="utf-8") as f:
        f.write(translated_text)

    print(f"Saved {base_name}_{code}.txt")

print("\nDone!")