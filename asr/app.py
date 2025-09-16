import os, io
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from faster_whisper import WhisperModel

ASR_MODEL = os.getenv("ASR_MODEL", "small.en")
ASR_LANG = os.getenv("ASR_LANG", "en")
ASR_BEAM_SIZE = int(os.getenv("ASR_BEAM_SIZE", "1"))

app = FastAPI(title="ASR (faster-whisper)")

# Load model once on startup (CPU)
model = WhisperModel(ASR_MODEL, device="cpu", compute_type="int8")

@app.get("/health")
def health():
    return {"status": "ok", "model": ASR_MODEL}

@app.post("/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    data = await audio.read()
    segments, info = model.transcribe(io.BytesIO(data), language=ASR_LANG, beam_size=ASR_BEAM_SIZE)
    text = "".join(seg.text for seg in segments).strip()
    return {"text": text, "language": info.language}
