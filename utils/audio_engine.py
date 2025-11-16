import os
import logging
from openai import OpenAI

logger = logging.getLogger("AUDIO_ENGINE")


class AudioEngine:
    def __init__(self):
        logger.info("Initializing Audio Engine...")
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    def speech_to_text(self, audio_bytes: bytes) -> str:
        logger.info(f"Running Whisper STT on {len(audio_bytes)} bytes...")
        try:
            result = self.client.audio.transcriptions.create(
                file=("input.wav", audio_bytes),
                model="whisper-1",
            )
            text = result.text or ""
            logger.info(f"STT result: {text}")
            return text
        except Exception:
            logger.exception("STT failed.")
            return ""

    def text_to_speech(self, text: str) -> bytes:
        logger.info(f"Running TTS on text length {len(text)}...")
        try:
            audio = self.client.audio.speech.create(
                model="gpt-4o-mini-tts",
                voice="alloy",
                input=text,
            )
            data = audio.read()
            logger.info(f"TTS returned {len(data)} bytes.")
            return data
        except Exception:
            logger.exception("TTS failed.")
            return b""
