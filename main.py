from faster_whisper import WhisperModel

print("Loading model...")

model = WhisperModel(
    "large-v3",
    device="cpu",
    compute_type="int8"
)

print("Model loaded!")

print("Starting transcription...")

segments, info = model.transcribe(
    "plumber.wav",
    language="hi",
    beam_size=5,
    vad_filter=False
)

print(f"Detected language: {info.language}")

with open("transcript.txt", "w", encoding="utf-8") as f:
    for segment in segments:
        line = f"[{segment.start:.2f} - {segment.end:.2f}] {segment.text}"
        print(line)
        f.write(line + "\n")

print("Done!")
