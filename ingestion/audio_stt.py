import whisper
import os


def extract_text_from_audio(audio_path: str) -> str:
    """
    Convert audio file to text using offline Whisper model.
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError("Audio file not found")

    model = whisper.load_model("base")
    result = model.transcribe(audio_path)

    return result["text"]
