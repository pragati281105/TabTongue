import os
import json
import tempfile
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from faster_whisper import WhisperModel

app = FastAPI()

# Mount the static files directory to serve JS modules
app.mount("/static", StaticFiles(directory="static"), name="static")

# Load faster-whisper model globally (using tiny on CPU for fast execution)
print("Loading faster-whisper model 'tiny' on CPU (int8)...")
whisper_model = WhisperModel("tiny", device="cpu", compute_type="int8")
print("Whisper model loaded successfully.")


# Serve index.html directly from the templates folder
@app.get("/")
async def get_index():
    template_path = os.path.join(os.path.dirname(__file__), "templates", "index.html")
    if not os.path.exists(template_path):
        return HTMLResponse(content="<h3>templates/index.html not found!</h3>", status_code=404)
    with open(template_path, "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content, status_code=200)

# Websocket endpoint for real-time streaming
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("WebSocket client connected")
    target_lang = "eng_Latn"  # default target language
    audio_buffer = bytearray()
    
    try:
        while True:
            # Wait for any data from the frontend
            data = await websocket.receive()
            if "text" in data:
                try:
                    payload = json.loads(data["text"])
                    if payload.get("type") == "config":
                        target_lang = payload.get("target_lang", target_lang)
                        print(f"Updated backend target language config to: {target_lang}")
                except Exception as e:
                    print(f"Error parsing client text message: {e}. Raw: {data['text']}")
            
            elif "bytes" in data:
                audio_bytes = data["bytes"]
                audio_buffer.extend(audio_bytes)
                
                # Write current buffer to temporary file for whisper decoding
                with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as temp_file:
                    temp_file.write(audio_buffer)
                    temp_path = temp_file.name
                
                try:
                    # Transcribe accumulated audio
                    segments, info = whisper_model.transcribe(temp_path, beam_size=5)
                    segments = list(segments)
                    full_text = " ".join([seg.text for seg in segments]).strip()
                    
                    print(f"Transcribed Text (detected: {info.language}): {full_text}")
                    
                    # For Phase 4, we just send transcript directly since we don't translate yet
                    await websocket.send_json({"translated": full_text})
                except Exception as e:
                    print(f"Transcription error: {e}")
                    await websocket.send_json({"error": str(e)})
                finally:
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
    except WebSocketDisconnect:
        print("WebSocket client disconnected")

if __name__ == "__main__":
    import uvicorn
    # Local server running on port 8000
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)
