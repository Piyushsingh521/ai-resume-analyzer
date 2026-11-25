"""Offline speech with explicit text fallback results."""
import io
import json
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

ROOT = Path(__file__).resolve().parents[1]


class SpeechEngine:
    def __init__(self, model_path=None):
        config = yaml.safe_load((ROOT / "config/config.yaml").read_text(encoding="utf-8"))["speech"]
        self.model_path = Path(model_path) if model_path is not None else ROOT / config["model_path"]
        self.max_seconds = config["max_recording_seconds"]
        self.model = None

    def transcribe(self, wav_bytes):
        if not self.model_path.is_dir():
            return "", "Local Vosk model unavailable. You can type your answer."
        try:
            import vosk

            with wave.open(io.BytesIO(wav_bytes), "rb") as source:
                if source.getnchannels() != 1 or source.getsampwidth() != 2 or source.getcomptype() != "NONE":
                    return "", "Use mono 16-bit PCM WAV or type your answer."
                if source.getnframes() / source.getframerate() > self.max_seconds:
                    return "", f"Recordings must be at most {self.max_seconds} seconds."
                if self.model is None:
                    self.model = vosk.Model(str(self.model_path))
                recognizer = vosk.KaldiRecognizer(self.model, source.getframerate())
                segments = []
                while chunk := source.readframes(4000):
                    if recognizer.AcceptWaveform(chunk):
                        segments.append(json.loads(recognizer.Result()).get("text", ""))
                segments.append(json.loads(recognizer.FinalResult()).get("text", ""))
            text = " ".join(segment for segment in segments if segment).strip()
            return text, "" if text else "No speech detected. Try again or type your answer."
        except Exception as error:
            return "", f"Offline transcription unavailable ({type(error).__name__}). You can type your answer."

    def synthesize(self, text):
        try:
            import pyttsx3

            with TemporaryDirectory() as directory:
                path = Path(directory) / "feedback.wav"
                engine = pyttsx3.init()
                try:
                    engine.save_to_file(text, str(path))
                    engine.runAndWait()
                finally:
                    engine.stop()
                audio = path.read_bytes()
                if len(audio) <= 44:
                    raise ValueError("Empty speech output")
                return audio, ""
        except Exception as error:
            return b"", f"Offline voice playback unavailable ({type(error).__name__}). Feedback is shown as text."
