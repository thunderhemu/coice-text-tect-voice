import os
import base64
import logging

from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

from utils.pdf_loader import PDFLoader
from utils.audio_engine import AudioEngine
from utils.rag_engine import RAGEngine

# ========= LOGGING CONFIG =========
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("VOICE-PDF-ASSISTANT")

# ========= ENV =========
load_dotenv()
if not os.getenv("OPENAI_API_KEY"):
    logger.warning("OPENAI_API_KEY is not set!")

app = FastAPI()

# Serve frontend
app.mount("/static", StaticFiles(directory="static"), name="static")

# Engines
pdf_loader = PDFLoader()
audio_engine = AudioEngine()
rag_engine = RAGEngine()


# ========= STARTUP =========
@app.on_event("startup")
def startup_event():
    logger.info("========== APPLICATION STARTUP ==========")
    logger.info("Checking & indexing PDFs...")
    pdf_loader.index_pdfs()
    logger.info("PDF indexing completed.")
    logger.info("=========================================")


# ========= MAIN ENDPOINT =========
@app.post("/ask")
async def ask_voice(file: UploadFile):
    try:
        logger.info("========== /ask CALLED ==========")
        logger.info(f"Received file: {file.filename}")

        audio_bytes = await file.read()
        logger.info(f"Audio bytes size: {len(audio_bytes)}")

        # 1) Speech-to-text
        logger.info("🔊 [STT] Running Whisper...")
        question = audio_engine.speech_to_text(audio_bytes)
        logger.info(f"STT QUESTION: {question}")

        if not question.strip():
            logger.error("STT returned empty text.")
            raise HTTPException(status_code=400, detail="Could not understand audio")

        # 2) Retrieval (RAG)
        logger.info("📚 [RAG] Searching PDFs...")
        context = rag_engine.search(question)
        logger.info(f"Context length: {len(context)} chars")

        # 3) LLM answer
        logger.info("🤖 [LLM] Generating answer...")
        answer = rag_engine.generate_answer(question, context)
        logger.info(f"LLM ANSWER: {answer}")

        # 4) Text-to-speech
        logger.info("🎧 [TTS] Generating audio...")
        audio_output = audio_engine.text_to_speech(answer)
        logger.info(f"TTS audio length: {len(audio_output)} bytes")

        if not audio_output:
            logger.error("TTS returned empty audio.")
            raise HTTPException(status_code=500, detail="TTS failed")

        # 5) Encode audio as base64 for browser
        audio_b64 = base64.b64encode(audio_output).decode("utf-8")

        logger.info("========== /ask COMPLETED ==========")

        return JSONResponse({
            "question": question,
            "answer": answer,
            "audio_base64": audio_b64
        })

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("❌ Error inside /ask endpoint")
        raise HTTPException(status_code=500, detail=str(e))
