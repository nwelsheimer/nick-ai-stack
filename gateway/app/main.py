import os, io, uuid, json
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse, FileResponse
import httpx

app = FastAPI(title="Nick AI Gateway")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434")
LLM_MODEL  = os.getenv("LLM_MODEL", "llama3.1:8b")
ASR_URL    = os.getenv("ASR_URL", "http://asr:8001")
TTS_URL    = os.getenv("TTS_URL", "http://piper:5000")
AUDIO_OUT  = "/tmp/audio"

os.makedirs(AUDIO_OUT, exist_ok=True)

@app.get("/api/health")
def health():
    return {"status": "ok", "llm": LLM_MODEL}

async def ollama_chat(prompt: str) -> str:
    """Call Ollama /api/chat."""
    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": "You are a helpful personal assistant."},
            {"role": "user", "content": prompt}
        ],
        "stream": False
    }
    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.post(f"{OLLAMA_URL}/api/chat", json=payload)
        r.raise_for_status()
        data = r.json()
        # Newer Ollama returns combined message in data["message"]["content"]
        if "message" in data and "content" in data["message"]:
            return data["message"]["content"]
        # Fallback for older responses
        return data.get("response") or ""

@app.post("/api/chat")
async def chat(
    input_text: Optional[str] = Form(default=None),
    voice: str = Form(default="en_US-lessac-medium"),
    tts: bool = Form(default=True),
    audio: Optional[UploadFile] = File(default=None)
):
    # If audio provided, transcribe first
    transcript = input_text or ""
    if audio and not input_text:
        async with httpx.AsyncClient(timeout=120) as client:
            files = {"audio": (audio.filename, await audio.read(), audio.content_type or "audio/wav")}
            r = await client.post(f"{ASR_URL}/transcribe", files=files)
            r.raise_for_status()
            transcript = r.json()["text"]

    if not transcript:
        return JSONResponse({"error": "No input_text or audio provided"}, status_code=400)

    reply = await ollama_chat(transcript)

    result = {"input": transcript, "reply": reply}

    if tts:
        # rhasspy/wyoming-piper exposes an HTTP server on port 5000.
        # Visit http://localhost:5000 in your browser to inspect the available endpoints & schema.
        # Default path used here:
        tts_endpoint = f"{TTS_URL}/api/tts"
        async with httpx.AsyncClient(timeout=120) as client:
            # Piper HTTP expects JSON {"text": "...", "voice": "..."} in recent builds.
            # If your image differs, open http://localhost:5000 and adjust accordingly.
            r = await client.post(tts_endpoint, json={"text": reply, "voice": voice})
            if r.status_code == 404:
                return JSONResponse(
                    {"error": "Piper HTTP path mismatch. Open http://localhost:5000 to see API docs and adjust TTS_URL or path."},
                    status_code=500
                )
            r.raise_for_status()
            # Service returns WAV bytes
            wav_bytes = r.content
            out_path = os.path.join(AUDIO_OUT, f"{uuid.uuid4()}.wav")
            with open(out_path, "wb") as f:
                f.write(wav_bytes)
            result["audio_file"] = out_path

    return result

@app.get("/api/audio/{filename}")
def get_audio(filename: str):
    path = os.path.join(AUDIO_OUT, filename)
    return FileResponse(path, media_type="audio/wav")
